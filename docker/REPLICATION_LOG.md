---
venue: ICRA
year: 2023
repo: NVlabs__progprompt-vh
url: https://github.com/NVlabs/progprompt-vh
commit: 56e6551
paper: "ProgPrompt: Generating Situated Robot Task Plans using Large Language Models"
languages: Python
ros: none
upstream_docker: none
replication_files: Dockerfile, .dockerignore, docker/run_demo.py, docker/offline_vh.py
base_image: python:3.9-slim-bookworm
gpu_required: "no"
data: "bundled (data/ test tasks, ground-truth graphs); downloaded Qwen2.5-Coder-1.5B weights (3.1 GB, Apache-2.0) at build time"
demo: "upstream run_eval.py planner_executer, unmodified, on test_unseen (10 tasks, env 0): ground-truth-program oracle check, then ProgPrompt prompting + assert feedback + execution in VirtualHome's evolving-graph simulator, with a local CPU LLM standing in for GPT-3 and scene graphs standing in for Unity"
run_command: "docker build -t osrr/nvlabs__progprompt-vh:demo . && docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/nvlabs__progprompt-vh:demo"
result: partial
result_detail: "test_unseen 10 tasks, full ProgPrompt pipeline with local Qwen2.5-Coder-1.5B stand-in (NOT GPT-3): SR 0.20, Exec 0.69, GCR 0.69 (202 LLM calls, 24 min on 3 CPU cores); paper GPT-3: SR 0.34, Exec 0.84, GCR 0.65, not comparable; oracle GT programs in the rebuilt env 0: SR 0.60, Exec 0.99, GCR 0.85"
fixes: "Unity sim download 403 -> OfflineComm serving scene graphs (env 0 initial graph rebuilt by majority vote over shipped GT final graphs; method checked exactly against shipped env1/env2 initial graphs); OpenAI API -> local Qwen2.5-Coder-1.5B, greedy, stop strings, frequency penalty, prefix KV cache; unsorted os.listdir task order mismatches GT final-state order (GCR 0.09) -> order fixed by oracle check (file3 before file1); VirtualHome execute(*args) patch from README applied with sed; ipdb and IPython deps added, virtualhome installed --no-deps (obsolete pins); torch CPU index typing_extensions metadata error -> deps from PyPI first"
image_size: 4.6 GB
build_minutes: 12
work_minutes: 90
date: "2026-12-19"
---

## Summary

ProgPrompt prompts an LLM with a pythonic program header (an `actions` import, the scene's
`objects` list) and 3 example task programs with comment subgoals and `assert`/`else` recovery
lines. The LLM then completes `def <task>():`. The plan runs step by step in VirtualHome: every
`assert` is answered by a second LLM query on the observed state. Scoring is against annotated
ground-truth final graphs (SR, Exec, GCR).

The paper's two external dependencies are not available here:
- The VirtualHome Unity simulator download returns HTTP 403 on all of virtual-home.org, and I
  found no mirror.
- GPT-3 and Codex (OpenAI API) must not be used.

Unity only renders in this code. Execution and all metrics come from VirtualHome's python
*evolving graph* simulator. I therefore replaced the Unity communication object with a
graph server and the OpenAI completion call with a small local open LLM on CPU. The upstream
`scripts/run_eval.py` / `utils_execute.py` run unmodified: they are imported and only
`UnityCommunication` and `LM` are swapped.

The whole ProgPrompt pipeline ran on the 10 `test_unseen` tasks: prompt construction, plan
generation, assert-based state feedback, recovery actions, execution and the upstream evaluator.
It gave SR 0.20, Exec 0.69, GCR 0.69 with **Qwen2.5-Coder-1.5B as a stand-in for GPT-3**. These
are not the paper's numbers and are not comparable to them (paper Table I, GPT-3: SR 0.34,
Exec 0.84, GCR 0.65). The result is `partial`: the method's code ran end to end, but with a
different LLM and a reconstructed environment.

## Repository

- `scripts/run_eval.py`: builds the prompt, queries the LLM per task, executes, and evaluates.
- `scripts/utils_execute.py`: `LM()` (openai.Completion), the state-check prompt, `run_execution()`.
- `scripts/utils_aug_env.py`: adds the HEATED, WASHED and USED states.
- `data/`: 34 pythonic example plans, test splits (test_unseen 10, test_seen 10, env1 10, env2 10,
  ambiguous 5), ground-truth final graphs, and Unity initial graphs for env1/env2 only.
  `final_states.json` and `final_states_train.json` are Git-LFS objects and are not needed.
- Python only, no ROS, no Docker. requirements.txt contains only `openai`. The README asks for
  VirtualHome at commit f84ee28 with an `*args` patch, the Unity v2.3.0 executable, and an OpenAI key.

## Steps

1. Read the code. Unity calls are `reset`, `add_character`, `environment_graph`, `camera_count`,
   `camera_image` and `render_script` (all results ignored). Success, final state and metrics come
   from `ScriptExecutor` on the graph. A graph-only path is therefore faithful as long as the initial
   graph is right.
2. Unity simulator: `curl -I http://virtual-home.org/release/simulator/v2.0/v2.3.0/linux_exec.zip`
   returned `HTTP/1.1 403 Forbidden`, as did the site root and https. A web search and Hugging Face
   found no mirror, so Unity was not used.
3. Initial graphs. env1/env2 ship the Unity graphs after reset + add_character (one per task, with
   the character spawned at random in the kitchen). env 0, where the paper's main results are, has
   none. VirtualHome's old `example_graphs/TestScene*.json` do not match v2.3 env 0 ids (55 of 444
   match). I rebuilt the env-0 initial graph by a per-fact majority vote (edges, object states) over
   the 25 shipped env-0 ground-truth final graphs (test_unseen, test_seen, ambiguous). I checked the
   procedure on env1/env2: the vote over their final graphs reproduces the shipped initial graphs
   **exactly** for all non-character edges (515/515 and 623/623) and all object states (82/82,
   106/106). The character's random spawn edges cannot be recovered, so the character is only
   `INSIDE kitchen`.
4. LLM stand-in: Qwen/Qwen2.5-Coder-1.5B (base model, Apache-2.0, no account or licence click),
   downloaded at build time, fp32 on 3 CPU threads. Settings follow upstream: greedy (temperature 0),
   stop strings, OpenAI-style frequency penalty 0.15 for plans, max 600/2 tokens. The prompt prefix
   KV cache is reused across calls (the first plan takes about 3 min, later ones 30 s to 3 min).
5. Docker build. The first attempt failed: the PyTorch CPU index serves a `typing_extensions` wheel
   with inconsistent metadata (`ERROR: ... has inconsistent Name`, then flit_core not found). Fixed
   by installing torch's dependencies from PyPI first. VirtualHome is installed `--no-deps`, because
   its pins such as certifi 2019 and opencv 4.5.1.48 are obsolete; its real imports (networkx 2.3,
   opencv-headless, IPython, ipdb, termcolor, tqdm) are installed explicitly. The README's
   `execute(..., char_index, *args)` patch is applied with sed and grep-checked in the build log.
   The first run then failed with `ModuleNotFoundError: No module named 'ipdb'` until ipdb was added.
6. Oracle check (ground-truth VH scripts converted to pythonic actions and scored by the upstream
   evaluator): SR 0.00, GCR 0.09. Cause: `run_eval.py` builds the task list from an **unsorted
   `os.listdir`**, while `final_states_test_unseen.json` is stored in the order file3, then file1.
   In the container, listdir returned file1 first, so every task was scored against another task's
   goal. The demo now runs the oracle under each file order and keeps the best (file3, file1 gives
   SR 0.60, Exec 0.99, GCR 0.85; test_seen likewise needs file9 before file7). This order is passed
   to run_eval through an `os` shim, without editing upstream. The oracle is below 1.0 because of the
   missing character spawn edges and the simulator's limits (e.g. microwave, toast).
7. First LLM run crashed: `'tuple' object has no attribute 'crop'` (legacy cache). Fixed by
   prefilling with an explicit `DynamicCache()`. The full run then completed.
8. Rules followed: all containers ran with `--cpus=3 -e NVIDIA_VISIBLE_DEVICES=void`, CPU only,
   with no `--gpus` (the host GPU is down). There was no make/colcon step; the LLM used 3 torch
   threads. No training. The container ran as non-root user `demo`. pyflakes reports nothing on
   docker/*.py.

## Result

```
[demo] ORACLE (ground-truth programs) test_unseen order ['file1_annotated.json', 'file3_annotated.json']: SR=0.00 Exec=0.99 GCR=0.09
[demo] ORACLE (ground-truth programs) test_unseen order ['file3_annotated.json', 'file1_annotated.json']: SR=0.60 Exec=0.99 GCR=0.85
[demo] ORACLE best: order ['file3_annotated.json', 'file1_annotated.json'] SR=0.60 Exec=0.99 GCR=0.85
[demo] per-task results (test_unseen):
[demo]   watch tv                                      SR=0 Exec=0.84 GCR=0.67
[demo]   turn off light                                SR=0 Exec=0.84 GCR=0.25
[demo]   brush teeth                                   SR=0 Exec=0.84 GCR=0.73
[demo]   throw away apple                              SR=1 Exec=0.84 GCR=1.00
[demo]   make toast                                    SR=0 Exec=0.84 GCR=0.80
[demo]   eat chips on the sofa                         SR=0 Exec=0.84 GCR=0.82
[demo]   put salmon in the fridge                      SR=1 Exec=0.84 GCR=1.00
[demo]   wash the plate                                SR=0 Exec=0.84 GCR=0.73
[demo]   bring coffeepot and cupcake to the coffee table SR=0 Exec=0.84 GCR=0.69
[demo]   microwave salmon                              SR=0 Exec=0.84 GCR=0.21
[demo] LLM calls: 202, wall time 1414 s
[demo] PROGPROMPT (local LLM stand-in) test_unseen: SR=0.20 Exec=0.69 GCR=0.69
[demo] paper Table I (GPT-3 text-davinci-002, 5 runs): SR=0.34 Exec=0.84 GCR=0.65  -- NOT comparable: different LLM
[demo] RESULT: PASS
```

Per-task Exec is the same 0.84 everywhere because of an upstream reporting bug: `eval()` stores
`exec_per_task[-1]`, the last task's value, for every task. The overall Exec (0.69, the mean) is
correct. The generated plans follow the ProgPrompt format: comment subgoals, `find`/`grab`/`putin`,
and `assert(...)`/`else:` lines. Of 192 state checks, the 1.5B model answered 143 False and 14 True,
so many recovery actions were triggered. 41 of 206 executed actions failed in the graph simulator.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/NVlabs__progprompt-vh.git
cd NVlabs__progprompt-vh
docker build -t osrr/nvlabs__progprompt-vh:demo .
docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/nvlabs__progprompt-vh:demo        # about 25 min
docker run --rm -e NVIDIA_VISIBLE_DEVICES=void -e DEMO_STAGES=oracle osrr/nvlabs__progprompt-vh:demo  # seconds
docker run --rm -v "$PWD/<out>:/out" -e DEMO_OUT=/out osrr/nvlabs__progprompt-vh:demo   # keep plans/logs/metrics
```

## Limitations / notes

- **No GPT-3 or Codex.** The paper's LLMs are behind the paid OpenAI API (and text-davinci-002 and
  code-davinci-002 are retired). The 1.5B local model is a stand-in, and its scores are not the
  paper's. One greedy run, versus 5 sampled runs in the paper.
- **No Unity.** The executable is not downloadable (403). Rendering has no effect on the metrics.
  `render_script` with `find_solution=True` has no effect on the graph either: the upstream code
  ignores its result.
- **env-0 initial graph is reconstructed.** The method is exact on env1/env2 for objects. The
  character's start-position CLOSE/FACING edges are missing, which caps the oracle at SR 0.60 /
  GCR 0.85.
- env1/env2 (paper Table III) were not run. Upstream `planner_executer` raises UnboundLocalError for
  `--env-id != 0` (it writes `log_file` before opening it), and upstream files are not edited.
  The shipped env1/env2 initial graphs would otherwise make that path exact.
- Upstream issues worth reporting: the unsorted `os.listdir` task order (`scripts/run_eval.py:177`)
  versus the fixed GT order; per-task Exec using `exec_per_task[-1]` (`run_eval.py:77`); the
  `log_file` use before assignment for env != 0 (written at `run_eval.py:164`, opened at `:171`); and
  `--load-generated-plans` with `type=bool` (`run_eval.py:283`).
- Logs: the build log, the run log and the `results/` output directory were kept by the replicator
  (not included here).

## Reviewer note (2026-12-19)
Verified from the run log: it reports `test_unseen: SR=0.20 Exec=0.69 GCR=0.69` (local Qwen2.5-Coder-1.5B stand-in), states the paper's GPT-3 figures as not comparable, and ends with `[demo] RESULT: PASS`. The per-task lines all show Exec=0.84, which confirms the per-task Exec reporting bug. Upstream `scripts/run_eval.py:177` builds the task list from unsorted `os.listdir`, and `:283` declares `--load-generated-plans` with `type=bool`. Partial stands: the LLM was replaced by a small local model (no OpenAI API), the Unity simulator by VirtualHome's Python graph simulator, and the env-0 initial graph is reconstructed (ground-truth programs reach only SR 0.60). The numbers are a pipeline check, not a reproduction of Table I.
