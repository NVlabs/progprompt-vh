"""Headless, CPU-only ProgPrompt demo on VirtualHome (no Unity, no OpenAI).

Runs the *unmodified* upstream scripts/run_eval.py ``planner_executer`` with
two substitutions (see offline_vh.py):
  UnityCommunication -> OfflineComm (graph-only VirtualHome, evolving graph)
  LM (OpenAI API)    -> LocalLM (small open code LLM on CPU, greedy)

Stages:
  1. oracle : the annotated ground-truth programs of the test set, converted to
              ProgPrompt's pythonic actions, are executed and scored with the
              upstream evaluator. This checks the offline environment.
  2. llm    : the ProgPrompt pipeline proper (prompt with 3 example programs,
              plan generation, assert-based state feedback, execution, SR/Exec/GCR).

Environment variables:
  PROGPROMPT_PATH  repository root (default: parent of this file)
  PROGPROMPT_MODEL local model directory (required for the llm stage)
  DEMO_STAGES      "oracle,llm" (default)
  DEMO_TEST_SET    test_unseen (default) | test_seen | ...
  DEMO_OUT         output directory (default: a new temporary directory)
"""
import argparse
import itertools
import json
import os
import re
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.setdefault("PROGPROMPT_PATH", os.path.dirname(HERE))
sys.path.insert(0, os.path.join(REPO, "scripts"))
sys.path.insert(0, HERE)

import run_eval  # noqa: E402  (upstream script, imported as a module)
import utils_execute  # noqa: E402
from offline_vh import OfflineComm, LocalLM  # noqa: E402

PAPER = {"test_unseen": {"SR": 0.34, "Exec": 0.84, "GCR": 0.65}}


class _OsShim:
    """``os`` as seen by run_eval.py, with a fixed order for the test-set folder.

    run_eval.py builds the task list from an unsorted ``os.listdir`` but scores
    it against final_states_<test_set>.json, which is stored in one specific
    file order (file3 before file1 for test_unseen).  The listing order is
    file-system dependent, so it is fixed here."""

    def __init__(self, folder, order):
        self._folder = os.path.normpath(folder)
        self._order = list(order)

    def listdir(self, path):
        if os.path.normpath(path) == self._folder:
            return list(self._order)
        return os.listdir(path)

    def __getattr__(self, name):
        return getattr(os, name)


def make_workdir():
    out = os.environ.get("DEMO_OUT") or tempfile.mkdtemp(prefix="progprompt_")
    os.makedirs(os.path.join(out, "results"), exist_ok=True)
    link = os.path.join(out, "data")
    if not os.path.exists(link):
        os.symlink(os.path.join(REPO, "data"), link)
    return out


def make_args(workdir, name, test_set, load_plans):
    return argparse.Namespace(
        progprompt_path=workdir, expt_name=name, openai_api_key="unused",
        unity_filename="offline", port="8000", display="0",
        gpt_version="text-davinci-002", env_id=0, test_set=test_set,
        prompt_task_examples="default", seed=0, prompt_num_examples=3,
        prompt_task_examples_ablation="none", load_generated_plans=load_plans)


def test_tasks(test_set, order):
    tasks = []
    folder = os.path.join(REPO, "data", test_set)
    for fn in order:  # same order as run_eval.py
        with open(os.path.join(folder, fn)) as f:
            for line in f:
                tasks.append(json.loads(line))
    return tasks


def oracle_plan(task_dict):
    """Ground-truth VH script lines -> ProgPrompt pythonic plan with comments."""
    lines = []
    for subgoal, steps in task_dict.items():
        lines.append("# " + subgoal)
        for s in steps:
            m = re.match(r"<char0> \[(\w+)\]((?: <[\w]+> \(\d+\))*)", s)
            objs = re.findall(r"<([\w]+)>", m.group(2))
            lines.append("{}({})".format(m.group(1).lower(), ", ".join("'%s'" % o for o in objs)))
    return "\n".join(lines)


def run(args):
    log_name = (f"{args.expt_name}_{args.prompt_task_examples}_{args.prompt_num_examples}examples"
                f"_{args.test_set}")
    run_eval.planner_executer(args=args)
    with open(os.path.join(args.progprompt_path, "results", log_name + "_metric.json")) as f:
        return json.load(f)


def main():
    stages = os.environ.get("DEMO_STAGES", "oracle,llm").split(",")
    test_set = os.environ.get("DEMO_TEST_SET", "test_unseen")
    workdir = make_workdir()
    run_eval.UnityCommunication = OfflineComm
    print(f"[demo] work dir: {workdir}")
    ok = True
    summary = {}

    folder = os.path.join(workdir, "data", test_set)
    files = sorted(os.listdir(folder))
    # order found by the oracle stage; used when that stage is skipped
    order = {"test_unseen": ["file3_annotated.json", "file1_annotated.json"]}.get(test_set, files)
    if "oracle" in stages:
        # choose the file order under which the ground-truth programs best
        # reach the ground-truth final states
        best = None
        for perm in itertools.permutations(files):
            plans = {}
            for t in test_tasks(test_set, perm):
                (name, steps), = t.items()
                plans[name] = oracle_plan(steps)
            run_eval.os = _OsShim(folder, perm)
            args = make_args(workdir, "oracle", test_set, True)
            with open(os.path.join(workdir, "results",
                                   f"oracle_default_3examples_{test_set}_plans.json"), "w") as f:
                json.dump(plans, f)
            res = run(args)["overall"]
            print(f"[demo] ORACLE (ground-truth programs) {test_set} order {list(perm)}: "
                  f"SR={res['SR']:.2f} Exec={res['Exec']:.2f} GCR={res['PSR']:.2f}")
            if best is None or res["PSR"] > best[0]["PSR"]:
                best = (res, perm)
        res, order = best
        summary["oracle"] = res
        summary["file_order"] = list(order)
        print(f"[demo] ORACLE best: order {list(order)} SR={res['SR']:.2f} "
              f"Exec={res['Exec']:.2f} GCR={res['PSR']:.2f}")
        ok &= res["Exec"] > 0.9
    run_eval.os = _OsShim(folder, order)

    if "llm" in stages:
        lm = LocalLM(os.environ["PROGPROMPT_MODEL"], threads=int(os.environ.get("DEMO_THREADS", "3")))

        def lm_fn(prompt, gpt_version, max_tokens=128, temperature=0, stop=None,
                  logprobs=1, frequency_penalty=0):
            return lm.complete(prompt, max_tokens=max_tokens, stop=stop,
                               frequency_penalty=frequency_penalty)

        run_eval.LM = lm_fn
        utils_execute.LM = lm_fn
        t0 = time.time()
        res_all = run(make_args(workdir, "local", test_set, False))
        res = res_all["overall"]
        summary["llm"] = res_all
        print(f"[demo] per-task results ({test_set}):")
        for k, v in res_all.items():
            if k != "overall":
                print(f"[demo]   {k:45s} SR={v['SR']} Exec={v['Exec']:.2f} GCR={v['PSR']:.2f}")
        print(f"[demo] LLM calls: {lm.calls}, wall time {time.time() - t0:.0f} s")
        print(f"[demo] PROGPROMPT (local LLM stand-in) {test_set}: SR={res['SR']:.2f} "
              f"Exec={res['Exec']:.2f} GCR={res['PSR']:.2f}")
        if test_set in PAPER:
            p = PAPER[test_set]
            print(f"[demo] paper Table I (GPT-3 text-davinci-002, 5 runs): SR={p['SR']} "
                  f"Exec={p['Exec']} GCR={p['GCR']}  -- NOT comparable: different LLM")
        ok &= res["Exec"] > 0

    with open(os.path.join(workdir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(f"[demo] outputs in {workdir}/results")
    print("[demo] RESULT: " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
