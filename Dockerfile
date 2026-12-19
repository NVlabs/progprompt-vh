# ProgPrompt on VirtualHome -- headless, CPU-only replication image.
#
# The paper's pipeline needs (a) the VirtualHome Unity simulator and (b) the
# OpenAI GPT-3/Codex completion API.  Neither is used here:
#   * plans are executed and scored on VirtualHome's python "evolving graph"
#     simulator (what run_eval.py already uses for execution and metrics);
#     the Unity calls are served from the scene graphs shipped in data/
#     (docker/offline_vh.py);
#   * the LLM is a small open model (Qwen2.5-Coder-1.5B, Apache-2.0) running
#     on CPU with greedy decoding.  Its numbers are NOT the paper's numbers.
# The upstream scripts/run_eval.py is imported and run unmodified.
#
# Build (downloads ~3 GB of model weights):
#   docker build -t osrr/nvlabs__progprompt-vh:demo .
# Run (oracle check + ProgPrompt on the 10 test_unseen tasks, ~30-60 min on 3 cores):
#   docker run --rm --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void osrr/nvlabs__progprompt-vh:demo
# Only the environment check (seconds):
#   docker run --rm -e DEMO_STAGES=oracle osrr/nvlabs__progprompt-vh:demo
# Keep the outputs:
#   docker run --rm -v "$PWD/out:/out" -e DEMO_OUT=/out osrr/nvlabs__progprompt-vh:demo
FROM python:3.9-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive PIP_NO_CACHE_DIR=1 PYTHONUNBUFFERED=1
RUN apt-get update && apt-get install -y --no-install-recommends git ca-certificates \
    && rm -rf /var/lib/apt/lists/*

# torch deps from PyPI first: the CPU wheel index serves a typing_extensions
# wheel with inconsistent metadata that current pip rejects
RUN pip install typing-extensions sympy filelock jinja2 networkx==2.3 fsspec \
    && pip install --index-url https://download.pytorch.org/whl/cpu torch==2.4.1 \
    && pip install transformers==4.46.3 huggingface_hub==0.26.2 "openai<1" \
       numpy==1.26.4 networkx==2.3 termcolor==1.1.0 tqdm pillow requests \
       opencv-python-headless==4.10.0.84 ipython==8.18.1 matplotlib==3.8.4

# VirtualHome python API at the commit tested by the authors; dependencies are
# installed above (its pinned certifi/opencv/plotly versions are obsolete).
# README note: add *args to JoinedExecutor.execute (execution.py line 67).
ARG VH_COMMIT=f84ee28a75b23318ee1bf652862b1c993269cd06
RUN git clone https://github.com/xavierpuigf/virtualhome.git /opt/virtualhome \
    && cd /opt/virtualhome && git checkout ${VH_COMMIT} && rm -rf .git \
    && sed -i '67s/char_index):/char_index, *args):/' src/virtualhome/simulation/evolving_graph/execution.py \
    && grep -n "char_index, \*args" src/virtualhome/simulation/evolving_graph/execution.py \
    && pip install --no-deps -e /opt/virtualhome
# utils_demo.py imports "unity_simulator.*" as a top-level package
ENV PYTHONPATH=/opt/virtualhome/src/virtualhome/simulation

ARG MODEL=Qwen/Qwen2.5-Coder-1.5B
ENV PROGPROMPT_MODEL=/opt/model
RUN python -c "from huggingface_hub import snapshot_download as d; d('${MODEL}', local_dir='/opt/model', allow_patterns=['*.json','*.safetensors','*.txt','merges.txt','vocab.json'])"

# imported at module level by virtualhome.simulation.environment
RUN pip install ipdb==0.13.9

COPY . /opt/progprompt
ENV PROGPROMPT_PATH=/opt/progprompt
RUN useradd -m demo
USER demo
WORKDIR /home/demo
CMD ["python", "/opt/progprompt/docker/run_demo.py"]
