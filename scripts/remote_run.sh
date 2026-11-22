#!/usr/bin/env bash
# Unified launcher to seamlessly switch between Modal and Colab backends.
#
# Examples:
#   # 1. GPU smoke check
#   BACKEND=modal bash scripts/remote_run.sh --check
#   BACKEND=colab SESSION=sc-a100-real bash scripts/remote_run.sh --check
#
#   # 2. Launch training (same command template for both Modal and Colab!)
#   BACKEND=modal RUN_NAME=exp5_s1 DETACH=1 bash scripts/remote_run.sh \
#     "python3 -u experiments/exp5_grpo_sc_ablation/run.py --stage stage1 --steps 200 --eval-every 20 --output-dir {output_dir} --resume"
#
#   BACKEND=colab SESSION=sc-a100-real RUN_NAME=exp5_s1 bash scripts/remote_run.sh \
#     "python3 -u experiments/exp5_grpo_sc_ablation/run.py --stage stage1 --steps 200 --eval-every 20 --output-dir {output_dir} --resume"
#
#   # 3. Check status / pull artifacts
#   BACKEND=colab SESSION=sc-a100-real RUN_NAME=exp5_s1 bash scripts/remote_run.sh --status
#   BACKEND=modal RUN_NAME=exp5_s1 bash scripts/remote_run.sh --pull ./modal_outputs/exp5_s1
#   BACKEND=colab SESSION=sc-a100-real RUN_NAME=exp5_s1 bash scripts/remote_run.sh --pull ./colab_outputs/exp5_s1
#
# Environment variables:
#   BACKEND         modal (default) | colab
#   GPU             Modal default: A100-80GB; Colab default: A100
#   RUN_NAME        Output folder name on remote storage (default: run)
#   CODE_DIR        Local repo root to upload (default: this script's repo root)
#   DETACH          Modal only: 1 to detach (default: 0)
#   SESSION         Colab only: session name (default: sc-a100-real)
#   PROXY_ENV       Proxy env assignment, e.g. 'HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890'
#                   Set PROXY_ENV='' for direct connection.
#   MODAL_BIN       Path to modal binary (default: modal)
#   COLAB_BIN       Path to colab binary (default: colab)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DEFAULT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

BACKEND="${BACKEND:-modal}"
RUN_NAME="${RUN_NAME:-run}"
CODE_DIR="${CODE_DIR:-${DEFAULT_ROOT}}"
DETACH="${DETACH:-0}"
SESSION="${SESSION:-sc-a100-real}"
MODAL_BIN="${MODAL_BIN:-modal}"
COLAB_BIN="${COLAB_BIN:-colab}"
MODAL_OUTPUTS_VOL="${MODAL_OUTPUTS_VOL:-mini-rl-outputs}"
COLAB_TIMEOUT="${COLAB_TIMEOUT:-35}"

if [[ -z "${PROXY_ENV+x}" ]]; then
  PROXY_ENV="HTTPS_PROXY=http://127.0.0.1:7890 HTTP_PROXY=http://127.0.0.1:7890"
fi

run_with_proxy() {
  if [[ -n "${PROXY_ENV}" ]]; then
    # shellcheck disable=SC2086
    env ${PROXY_ENV} "$@"
  else
    "$@"
  fi
}

run_colab_guarded() {
  run_with_proxy perl -e 'alarm shift; exec @ARGV' "${COLAB_TIMEOUT}" "${COLAB_BIN}" "$@"
}

usage() {
  sed -n '2,32p' "$0" | sed 's/^# \{0,1\}//'
}

if [[ $# -lt 1 ]]; then
  usage
  exit 1
fi

ACTION="train"
TARGET_ARG=""
case "$1" in
  -h|--help)
    usage
    exit 0
    ;;
  --check)
    ACTION="check"
    ;;
  --status)
    ACTION="status"
    ;;
  --pull)
    ACTION="pull"
    TARGET_ARG="${2:-./outputs_${BACKEND}/${RUN_NAME}}"
    ;;
  *)
    ACTION="train"
    TARGET_ARG="$1"
    ;;
esac

case "${BACKEND}" in
  modal)
    MODAL_GPU="${GPU:-${MODAL_GPU:-A100-80GB}}"
    export MODAL_GPU
    export MODAL_CODE_DIR="${CODE_DIR}"
    case "${ACTION}" in
      check)
        run_with_proxy "${MODAL_BIN}" run "${SCRIPT_DIR}/modal_train.py" --mode check
        ;;
      train)
        DETACH_FLAG=()
        if [[ "${DETACH}" == "1" ]]; then
          DETACH_FLAG=(--detach)
        fi
        run_with_proxy "${MODAL_BIN}" run ${DETACH_FLAG[@]+"${DETACH_FLAG[@]}"} "${SCRIPT_DIR}/modal_train.py" \
          --mode train \
          --run-name "${RUN_NAME}" \
          --cmd "${TARGET_ARG}"
        ;;
      status)
        run_with_proxy "${MODAL_BIN}" app list
        echo "--- Volume ${MODAL_OUTPUTS_VOL}/${RUN_NAME} ---"
        run_with_proxy "${MODAL_BIN}" volume ls "${MODAL_OUTPUTS_VOL}" "${RUN_NAME}" || true
        ;;
      pull)
        mkdir -p "${TARGET_ARG}"
        for fname in results.json plot.png train.log environment.json; do
          run_with_proxy "${MODAL_BIN}" volume get --force "${MODAL_OUTPUTS_VOL}" "${RUN_NAME}/${fname}" "${TARGET_ARG}/${fname}" 2>/dev/null || true
        done
        echo "Downloaded Modal outputs (excluding large *.training.pt checkpoints) to ${TARGET_ARG}"
        ;;
    esac
    ;;

  colab)
    COLAB_GPU="${GPU:-A100}"
    REMOTE_DIR="/content/${RUN_NAME}"
    LOG_FILE="${REMOTE_DIR}/train.log"
    DONE_FILE="${REMOTE_DIR}/DONE"
    PID_FILE="${REMOTE_DIR}/pid"
    case "${ACTION}" in
      check)
        run_colab_guarded new -s "${SESSION}" --gpu "${COLAB_GPU}" || true
        run_colab_guarded exec -s "${SESSION}" --timeout 30 -c \
          "nvidia-smi --query-gpu=name,memory.total --format=csv,noheader && python3 -c 'import torch; print(\"torch:\", torch.__version__, \"cuda:\", torch.cuda.is_available())'"
        ;;
      train)
        run_colab_guarded new -s "${SESSION}" --gpu "${COLAB_GPU}" || true
        echo "Uploading code from ${CODE_DIR} to Colab session ${SESSION}..."
        TAR_TMP="$(mktemp /tmp/mini_rl_sync.XXXXXX.tar.gz)"
        trap 'rm -f "${TAR_TMP}"' EXIT
        tar -czf "${TAR_TMP}" \
          --exclude='.git' \
          --exclude='__pycache__' \
          --exclude='*.pyc' \
          --exclude='*.training.pt' \
          --exclude='*.html' \
          --exclude='.venv' \
          -C "${CODE_DIR}" src experiments scripts
        run_colab_guarded upload -s "${SESSION}" "${TAR_TMP}" /content/mini_rl_sync.tar.gz
        RENDERED_CMD="${TARGET_ARG//\{output_dir\}/${REMOTE_DIR}}"
        FULL_CMD="mkdir -p /content/workspace ${REMOTE_DIR} && tar -xzf /content/mini_rl_sync.tar.gz -C /content/workspace && cd /content/workspace && (python3 -c 'import vllm' 2>/dev/null || uv pip install --system vllm) && export PYTHONUNBUFFERED=1 VLLM_ENABLE_V1_MULTIPROCESSING=0 PYTORCH_ALLOC_CONF=expandable_segments:True PYTHONPATH=/content/workspace && ${RENDERED_CMD}"
        run_colab_guarded exec -s "${SESSION}" --timeout 45 -f "${SCRIPT_DIR}/colab_bg_runner.py" \
          --env ACTION=launch \
          --env "LOG_FILE=${LOG_FILE}" \
          --env "DONE_FILE=${DONE_FILE}" \
          --env "PID_FILE=${PID_FILE}" \
          --env "CMD=${FULL_CMD}"
        ;;
      status)
        run_colab_guarded exec -s "${SESSION}" --timeout 30 -f "${SCRIPT_DIR}/colab_bg_runner.py" \
          --env ACTION=status \
          --env "LOG_FILE=${LOG_FILE}" \
          --env "DONE_FILE=${DONE_FILE}" \
          --env "PID_FILE=${PID_FILE}"
        ;;
      pull)
        mkdir -p "${TARGET_ARG}"
        for fname in results.json plot.png train.log environment.json; do
          run_colab_guarded download -s "${SESSION}" "${REMOTE_DIR}/${fname}" "${TARGET_ARG}/${fname}" 2>/dev/null || true
        done
        echo "Downloaded Colab outputs to ${TARGET_ARG}"
        ;;
    esac
    ;;

  *)
    echo "Unsupported BACKEND='${BACKEND}'. Expected 'modal' or 'colab'." >&2
    exit 1
    ;;
esac
