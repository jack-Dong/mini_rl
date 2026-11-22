#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 -u experiments/exp9_uniform_smooth_curriculum/run.py \
  --methods exp9_b0_static_uniform_sc_pp exp9_b1_smooth_err_uniform_sc_pp \
  --steps 100 \
  --eval-every 20 \
  --eval-prompts 256 \
  --val-prompts 128 \
  --micro-batch-size 4 \
  --gpu-memory-utilization 0.22 \
  --max-model-len 768 \
  --resume "$@"
