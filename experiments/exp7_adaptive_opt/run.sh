#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

export PYTHONPATH="$ROOT:${PYTHONPATH:-}"
export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTORCH_ALLOC_CONF=expandable_segments:True

python3 -m unittest discover -s "$ROOT/tests" -v
python3 -u experiments/exp7_adaptive_opt/run.py \
  --methods exp7_g1_stable exp7_g2_grad_curr exp7_g3_sc_pp \
  --steps 100 \
  --eval-every 20 \
  --num-prompts 4 \
  --group-size 8 \
  --eval-prompts 64 \
  --max-new-tokens 512 \
  --max-model-len 768 \
  --micro-batch-size 4 \
  --no-enforce-eager \
  --lr 0.01 \
  --max-grad-norm 2.0 \
  --staleness 2 \
  --weight-mismatch-sigma 0.02 \
  --topk 128 \
  --tis-max 2.0 \
  --vllm-dtype float16 \
  --gpu-memory-utilization 0.22 \
  --seed 0 \
  --resume "$@"
