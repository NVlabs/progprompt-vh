"""Offline stand-ins for the two external services ProgPrompt needs.

* ``OfflineComm`` replaces ``UnityCommunication`` (the VirtualHome Unity
  simulator, whose download server is unreachable).  ProgPrompt only uses
  Unity for the environment graph and for rendering; the plan execution and
  the success metrics run on VirtualHome's python *evolving graph* simulator.
  - env 1 / env 2: the repository ships the Unity graphs recorded after
    ``reset`` + ``add_character`` (data/final_states/initial_states_env*.json),
    they are returned unchanged, one per task.
  - env 0: no initial graph is shipped.  It is rebuilt by a per-fact majority
    vote over the shipped env-0 ground-truth final graphs (each task changes
    only a few facts).  The same vote reproduces the shipped env-1/env-2
    initial graphs exactly (all non-character edges and object states).  The
    character's random spawn is replaced by "character INSIDE kitchen".
* ``LocalLM`` replaces the OpenAI completion API (GPT-3 / Codex) by a small
  open code model running on CPU with greedy decoding, stop strings and the
  OpenAI-style frequency penalty.
"""
import copy
import json
import os
from collections import Counter

import torch
from transformers import (AutoModelForCausalLM, AutoTokenizer, DynamicCache, LogitsProcessor,
                          LogitsProcessorList)

ENV0_GT_FILES = ["final_states_test_unseen.json", "final_states_test_seen.json",
                 "final_states_test_unseen_ambiguous_goals.json"]


def _read_lines(path):
    with open(path, "r") as f:
        return [json.loads(line) for line in f if line.strip()]


def reconstruct_initial_graph(graphs):
    """Majority vote of edges and object states over final graphs of one scene."""
    n = len(graphs)
    edge_count, state_count = Counter(), Counter()
    for g in graphs:
        edge_count.update({(e["from_id"], e["relation_type"], e["to_id"]) for e in g["edges"]})
        for node in g["nodes"]:
            state_count.update({(node["id"], s) for s in node["states"]})
    char_ids = {nd["id"] for nd in graphs[0]["nodes"] if nd["class_name"] == "character"}
    edges = sorted(k for k, v in edge_count.items() if v > n / 2
                   and k[0] not in char_ids and k[2] not in char_ids)
    nodes = []
    for node in graphs[0]["nodes"]:
        node = copy.deepcopy(node)
        node["states"] = sorted(s for (i, s), v in state_count.items() if i == node["id"] and v > n / 2)
        nodes.append(node)
    return {"nodes": nodes,
            "edges": [{"from_id": a, "relation_type": r, "to_id": b} for a, r, b in edges]}


def strip_character(graph):
    char_ids = {nd["id"] for nd in graph["nodes"] if nd["class_name"] == "character"}
    return {"nodes": [nd for nd in graph["nodes"] if nd["id"] not in char_ids],
            "edges": [e for e in graph["edges"]
                      if e["from_id"] not in char_ids and e["to_id"] not in char_ids]}


class OfflineComm:
    """Drop-in for the subset of UnityCommunication used by scripts/run_eval.py."""

    def __init__(self, file_name=None, port=None, x_display=None, data_dir=None):
        self.data_dir = data_dir or os.path.join(os.environ["PROGPROMPT_PATH"], "data", "final_states")
        self.env_id = 0
        self.with_char = False
        self.n_chars_added = {}
        self.base = {}

    def _base_graph(self, env_id):
        if env_id not in self.base:
            if env_id == 0:
                graphs = []
                for fn in ENV0_GT_FILES:
                    graphs += _read_lines(os.path.join(self.data_dir, fn))
                g = reconstruct_initial_graph(graphs)
                char = next(nd for nd in g["nodes"] if nd["class_name"] == "character")
                kitchen = next(nd for nd in g["nodes"] if nd["class_name"] == "kitchen")
                g["edges"].append({"from_id": char["id"], "relation_type": "INSIDE", "to_id": kitchen["id"]})
                self.base[0] = [g]
            else:
                self.base[env_id] = _read_lines(os.path.join(self.data_dir, f"initial_states_env{env_id}.json"))
        return self.base[env_id]

    def reset(self, env_id=0):
        self.env_id = env_id
        self.with_char = False
        return True

    def add_character(self, *args, **kwargs):
        self.with_char = True
        self.n_chars_added[self.env_id] = self.n_chars_added.get(self.env_id, 0) + 1
        return True

    def environment_graph(self):
        graphs = self._base_graph(self.env_id)
        if not self.with_char:
            return True, strip_character(graphs[0])
        k = (self.n_chars_added[self.env_id] - 1) % len(graphs)
        return True, copy.deepcopy(graphs[k])

    def camera_count(self):
        return True, 10

    def camera_image(self, camera_ids, **kwargs):
        return True, [None for _ in camera_ids]

    def render_script(self, script, **kwargs):
        return True, {}


class _FrequencyPenalty(LogitsProcessor):
    """OpenAI-style frequency penalty on the tokens generated so far."""

    def __init__(self, penalty, prompt_len):
        self.penalty = penalty
        self.prompt_len = prompt_len

    def __call__(self, input_ids, scores):
        if self.penalty == 0:
            return scores
        for b in range(input_ids.shape[0]):
            gen = input_ids[b, self.prompt_len:]
            if gen.numel():
                ids, counts = torch.unique(gen, return_counts=True)
                scores[b, ids] -= self.penalty * counts.to(scores.dtype)
        return scores


class LocalLM:
    """Greedy completion with a local causal LM; keeps the KV cache of the
    previous prompt so that the long shared ProgPrompt prefix is encoded once."""

    def __init__(self, model_dir, threads=3):
        torch.set_num_threads(threads)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForCausalLM.from_pretrained(model_dir, torch_dtype=torch.float32)
        self.model.eval()
        self.cache_ids = None
        self.cache = None
        self.calls = 0

    @torch.no_grad()
    def complete(self, prompt, max_tokens=128, stop=None, frequency_penalty=0.0, **_):
        self.calls += 1
        ids = self.tok(prompt, return_tensors="pt").input_ids
        past = None
        if self.cache_ids is not None:
            n = min(len(self.cache_ids), ids.shape[1] - 1)
            common = 0
            while common < n and self.cache_ids[common] == ids[0, common].item():
                common += 1
            if common > 64:
                past = copy.deepcopy(self.cache)
                past.crop(common)
        if past is None:
            out = self.model(ids[:, :-1], past_key_values=DynamicCache(), use_cache=True)
            past = out.past_key_values
        else:
            common = past.get_seq_length()
            if common < ids.shape[1] - 1:
                out = self.model(ids[:, common:-1], past_key_values=past, use_cache=True)
                past = out.past_key_values
        self.cache_ids = ids[0, :-1].tolist()
        self.cache = copy.deepcopy(past)

        gen = self.model.generate(
            ids, attention_mask=torch.ones_like(ids), past_key_values=past,
            max_new_tokens=max_tokens, do_sample=False, num_beams=1,
            stop_strings=stop or None, tokenizer=self.tok,
            logits_processor=LogitsProcessorList([_FrequencyPenalty(frequency_penalty, ids.shape[1])]),
            pad_token_id=self.tok.eos_token_id)
        text = self.tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
        for s in stop or []:
            if s in text:
                text = text.split(s)[0]
        return {"choices": [{"text": text}]}, text.strip()
