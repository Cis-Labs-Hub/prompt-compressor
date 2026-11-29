#!/bin/bash
# Runs on the Colab VM (detached). Installs vLLM, then runs the teacher pilot.
set -x
cd /content
python -V; nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
T=$(date +%s)
pip install -q vllm 2>&1 | tail -3
echo "[install] $(( $(date +%s) - T ))s"
pip list 2>/dev/null | grep -i -E "^(vllm|torch|transformers|datasets) "
python pilot_teacher.py "$@"
echo "[exit] $?"
