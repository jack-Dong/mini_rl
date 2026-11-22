#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../.." && pwd)"
cd "${ROOT_DIR}"

export VLLM_ENABLE_V1_MULTIPROCESSING=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

python3 -u experiments/exp8_smooth_error_curriculum/run.py \
  --methods exp8_b0_static_sc_pp exp8_b1_smooth_err_sc_pp \
  --steps 100 \
  --eval-every 20 \
  --num-prompts 4 \
  --group-size 8 \
  --eval-prompts 64 \
  --max-new-tokens 512 \
  --micro-batch-size 4 \
  --lr 0.01 \
  --staleness 2 \
  --weight-mismatch-sigma 0.02 \
  --vllm-dtype float16 \
  --gpu-memory-utilization 0.22 \
  --max-model-len 768 \
  --seed 0 \
  --resume "$@"
