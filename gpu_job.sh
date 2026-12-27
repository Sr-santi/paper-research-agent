#!/bin/bash
# Runs inside the job: vLLM comes with the image, and the agent gets its own environment with our locked versions.
set -euo pipefail
cp -r /in /tmp/work && cd /tmp/work
command -v uv >/dev/null || pip install -q uv
uv venv -q /tmp/agent --python 3.12 && uv pip install -q --python /tmp/agent/bin/python --constraint <(echo "litellm<0") -r requirements.txt
/tmp/agent/bin/python -W ignore -c 'import agents, gpu; assert agents.Tools("linked").c.search("cricket league", 3)'  # fail before the slow start of the model
/tmp/agent/bin/python -W ignore gpu.py run "$@"
