#!/usr/bin/env bash
# 实验六：在 Exp5 旗舰 Best Combo 设定下进行 100 步控制变量对比（原版 SC vs 改进 SC+）
set -euo pipefail

EXP_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${EXP_DIR}/../.." && pwd)"
COLAB_BIN="${COLAB_BIN:-/Users/dongshizhou/.local/bin/colab}"
PROXY_ENV="${PROXY_ENV:-HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890}"
SESSION_A="${SESSION_A:-exp6-sc}"
SESSION_B="${SESSION_B:-exp6-sc-plus}"
STEPS="${STEPS:-100}"
EVAL_EVERY="${EVAL_EVERY:-20}"

run_colab() {
  env ${PROXY_ENV} "${COLAB_BIN}" "$@"
}

ensure_vm_ready() {
  local sess="$1"
  echo "=== 准备 Colab A100 实例 (${sess}) ==="
  run_colab new -s "${sess}" --gpu A100 || true
  run_colab exec -s "${sess}" --timeout 45 -f "${ROOT_DIR}/scripts/colab_bg_runner.py" \
    --env ACTION=launch \
    --env LOG_FILE=/content/install_vllm.log \
    --env DONE_FILE=/content/DONE_vllm \
    --env PID_FILE=/content/pid_vllm \
    --env "CMD=python3 -c 'import vllm' 2>/dev/null || uv pip install --system vllm"

  while true; do
    local inst_out
    inst_out="$(run_colab exec -s "${sess}" --timeout 30 -f "${ROOT_DIR}/scripts/colab_bg_runner.py" \
      --env ACTION=status \
      --env LOG_FILE=/content/install_vllm.log \
      --env DONE_FILE=/content/DONE_vllm \
      --env PID_FILE=/content/pid_vllm || true)"
    echo "[${sess} install] $(echo "${inst_out}" | grep STATUS || echo 'checking...')"
    if echo "${inst_out}" | grep -q "done_code=0"; then
      break
    fi
    sleep 20
  done

  run_colab exec -s "${sess}" --timeout 30 -f "${ROOT_DIR}/scripts/colab_bg_runner.py" \
    --env ACTION=launch --env LOG_FILE=/tmp/mkdir.log --env DONE_FILE=/tmp/DONE_mkdir --env PID_FILE=/tmp/pid_mkdir \
    --env "CMD=mkdir -p /content/src /content/experiments/exp6_sc_plus_comparison /content/tests" || true
  for f in __init__.py countdown.py losses.py engine.py experiment_identity.py vllm_suite.py; do
    run_colab upload -s "${sess}" "${ROOT_DIR}/src/${f}" "/content/src/${f}"
  done
  run_colab upload -s "${sess}" "${EXP_DIR}/run.py" "/content/experiments/exp6_sc_plus_comparison/run.py"
  run_colab upload -s "${sess}" "${ROOT_DIR}/tests/test_sc_plus.py" "/content/tests/test_sc_plus.py"
}

cd "${ROOT_DIR}"
COMMON_FLAGS="--steps ${STEPS} --eval-every ${EVAL_EVERY} --num-prompts 4 --group-size 8 --eval-prompts 64 --max-new-tokens 512 --max-model-len 768 --micro-batch-size 4 --no-enforce-eager --lr 0.01 --max-grad-norm 2.0 --staleness 2 --weight-mismatch-sigma 0.02 --topk 128 --tis-max 2.0 --vllm-dtype float16 --gpu-memory-utilization 0.22 --seed 0 --resume"

ensure_vm_ready "${SESSION_A}"
ensure_vm_ready "${SESSION_B}"

echo "=== 启动分片一 (${SESSION_A}): best_combo_sc ==="
run_colab exec -s "${SESSION_A}" --timeout 45 -f "${ROOT_DIR}/scripts/colab_bg_runner.py" \
  --env ACTION=launch \
  --env LOG_FILE=/content/exp6_sc/train.log \
  --env DONE_FILE=/content/exp6_sc/DONE \
  --env PID_FILE=/content/exp6_sc/pid \
  --env "CMD=cd /content && PYTHONPATH=/content python3 -m unittest discover -s /content/tests -v && mkdir -p /content/exp6_sc && VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=/content python3 -u /content/experiments/exp6_sc_plus_comparison/run.py ${COMMON_FLAGS} --methods best_combo_sc --output-dir /content/exp6_sc"

echo "=== 启动分片二 (${SESSION_B}): best_combo_sc_plus ==="
run_colab exec -s "${SESSION_B}" --timeout 45 -f "${ROOT_DIR}/scripts/colab_bg_runner.py" \
  --env ACTION=launch \
  --env LOG_FILE=/content/exp6_sc_plus/train.log \
  --env DONE_FILE=/content/exp6_sc_plus/DONE \
  --env PID_FILE=/content/exp6_sc_plus/pid \
  --env "CMD=cd /content && PYTHONPATH=/content python3 -m unittest discover -s /content/tests -v && mkdir -p /content/exp6_sc_plus && VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=/content python3 -u /content/experiments/exp6_sc_plus_comparison/run.py ${COMMON_FLAGS} --methods best_combo_sc_plus --output-dir /content/exp6_sc_plus"

done_a=0
done_b=0
while [[ "${done_a}" -eq 0 || "${done_b}" -eq 0 ]]; do
  if [[ "${done_a}" -eq 0 ]]; then
    st_a="$(run_colab exec -s "${SESSION_A}" --timeout 30 -f "${ROOT_DIR}/scripts/colab_bg_runner.py" \
      --env ACTION=status --env LOG_FILE=/content/exp6_sc/train.log \
      --env DONE_FILE=/content/exp6_sc/DONE --env PID_FILE=/content/exp6_sc/pid || true)"
    echo "[${SESSION_A}] $(echo "${st_a}" | grep STATUS || echo 'checking...')"
    run_colab download -s "${SESSION_A}" /content/exp6_sc/results.json "${EXP_DIR}/results_sc.json" || true
    run_colab download -s "${SESSION_A}" /content/exp6_sc/train.log "${EXP_DIR}/train_sc.log" || true
    echo "${st_a}" | grep -q "done_code=0" && done_a=1
  fi
  if [[ "${done_b}" -eq 0 ]]; then
    st_b="$(run_colab exec -s "${SESSION_B}" --timeout 30 -f "${ROOT_DIR}/scripts/colab_bg_runner.py" \
      --env ACTION=status --env LOG_FILE=/content/exp6_sc_plus/train.log \
      --env DONE_FILE=/content/exp6_sc_plus/DONE --env PID_FILE=/content/exp6_sc_plus/pid || true)"
    echo "[${SESSION_B}] $(echo "${st_b}" | grep STATUS || echo 'checking...')"
    run_colab download -s "${SESSION_B}" /content/exp6_sc_plus/results.json "${EXP_DIR}/results_sc_plus.json" || true
    run_colab download -s "${SESSION_B}" /content/exp6_sc_plus/train.log "${EXP_DIR}/train_sc_plus.log" || true
    echo "${st_b}" | grep -q "done_code=0" && done_b=1
  fi

  python3 -B "${EXP_DIR}/run.py" --merge-parts "${EXP_DIR}/results_sc.json" "${EXP_DIR}/results_sc_plus.json" --output-dir "${EXP_DIR}" || true
  if [[ "${done_a}" -eq 0 || "${done_b}" -eq 0 ]]; then
    sleep 90
  fi
done

run_colab stop -s "${SESSION_A}" || true
run_colab stop -s "${SESSION_B}" || true
echo "实验六全部完成，结果已保存至 ${EXP_DIR}"
