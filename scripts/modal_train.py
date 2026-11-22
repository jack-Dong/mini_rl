"""Run mini_rl GPU checks and RL training jobs on Modal (https://modal.com/docs/guide).

Quick start:
  1. Authenticate once:
       modal setup
       modal token info

  2. Verify cloud GPU & dependencies (default GPU: A100-80GB):
       modal run scripts/modal_train.py --mode check
     Or test on a smaller GPU first:
       MODAL_GPU=L4 modal run scripts/modal_train.py --mode check

  3. Run a training command on Modal (outputs persist in Volume `mini-rl-outputs`):
       modal run --detach scripts/modal_train.py \
         --mode train \
         --run-name exp5_stage1_modal \
         --cmd "python3 -u experiments/exp5_grpo_sc_ablation/run.py --stage stage1 --steps 200 --eval-every 20 --output-dir {output_dir} --resume"

  4. Download saved logs/results/checkpoints back to your machine:
       modal volume ls mini-rl-outputs
       modal volume get mini-rl-outputs exp5_stage1_modal ./modal_outputs
"""
from __future__ import annotations

import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

import modal

APP_NAME = os.environ.get("MODAL_APP_NAME", "mini-rl-training")
GPU_SPEC = os.environ.get("MODAL_GPU", "A100-80GB")
TIMEOUT_SECONDS = int(os.environ.get("MODAL_TIMEOUT", str(24 * 60 * 60)))
COMMIT_INTERVAL_SECONDS = int(os.environ.get("MODAL_COMMIT_INTERVAL", "300"))
HF_SECRET_NAME = os.environ.get("MODAL_HF_SECRET", "").strip()

REPO_ROOT = Path(
    os.environ.get("MODAL_CODE_DIR", str(Path(__file__).resolve().parent.parent))
).resolve()

IGNORE_PATTERNS = [
    ".git",
    ".git/**",
    "**/__pycache__",
    "**/__pycache__/**",
    "**/*.pyc",
    "**/*.pyo",
    "**/*.training.pt",
    ".venv",
    ".venv/**",
    "venv",
    "venv/**",
    ".DS_Store",
    "**/.DS_Store",
    "*.html",
]

train_image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git")
    .uv_pip_install(
        "torch==2.14.0",
        "vllm==0.34.0",
        "transformers==5.22.1",
        "numpy",
        "matplotlib",
        "huggingface_hub[hf_transfer]",
    )
    .env(
        {
            "PYTHONUNBUFFERED": "1",
            "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "HF_XET_HIGH_PERFORMANCE": "1",
            "HF_HOME": "/root/.cache/huggingface",
            "VLLM_CACHE_ROOT": "/root/.cache/vllm",
            "PYTHONPATH": "/workspace",
        }
    )
    .add_local_dir(
        REPO_ROOT,
        remote_path="/workspace",
        copy=False,
        ignore=IGNORE_PATTERNS,
    )
)

hf_cache_vol = modal.Volume.from_name("mini-rl-hf-cache", create_if_missing=True)
vllm_cache_vol = modal.Volume.from_name("mini-rl-vllm-cache", create_if_missing=True)
outputs_vol = modal.Volume.from_name("mini-rl-outputs", create_if_missing=True)

VOLUMES = {
    "/root/.cache/huggingface": hf_cache_vol,
    "/root/.cache/vllm": vllm_cache_vol,
    "/outputs": outputs_vol,
}

SECRETS = [modal.Secret.from_name(HF_SECRET_NAME)] if HF_SECRET_NAME else []

app = modal.App(APP_NAME)


@app.function(
    image=train_image,
    gpu=GPU_SPEC,
    volumes=VOLUMES,
    secrets=SECRETS,
    timeout=30 * 60,
)
def gpu_check() -> dict[str, str]:
    """Verify CUDA GPU availability, package versions, and basic tensor math."""
    import numpy as np
    import torch
    import transformers
    import vllm

    assert torch.cuda.is_available(), "CUDA is not available in the Modal container."
    props = torch.cuda.get_device_properties(0)
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = props.total_memory / (1024**3)

    x = torch.randn((2048, 2048), device="cuda", dtype=torch.bfloat16)
    y = x @ x
    torch.cuda.synchronize()

    info = {
        "gpu": str(gpu_name),
        "vram_gb": f"{vram_gb:.1f}",
        "cuda": f"{torch.version.cuda}",
        "torch": f"{torch.__version__}",
        "vllm": f"{vllm.__version__}",
        "transformers": f"{transformers.__version__}",
        "numpy": f"{np.__version__}",
        "matmul_checksum": f"{float(y[0, 0].item()):.4f}",
        "workspace_files": str(sorted(p.name for p in Path("/workspace").iterdir())),
    }
    print("=== Modal GPU Environment Check Passed ===")
    for key, value in info.items():
        print(f"  {key}: {value}")
    return info


@app.function(
    image=train_image,
    gpu=GPU_SPEC,
    volumes=VOLUMES,
    secrets=SECRETS,
    timeout=TIMEOUT_SECONDS,
)
def run_training(cmd: str, run_name: str) -> dict[str, object]:
    """Execute a shell training command inside /workspace and persist outputs to Modal Volume."""
    os.chdir("/workspace")

    output_dir = Path("/outputs") / run_name
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train.log"

    rendered_cmd = cmd.format(output_dir=shlex.quote(str(output_dir)))
    print(f"[modal_train] GPU_SPEC={GPU_SPEC}")
    print(f"[modal_train] run_name={run_name}")
    print(f"[modal_train] output_dir={output_dir}")
    print(f"[modal_train] cmd={rendered_cmd}")

    stop_event = threading.Event()

    def _periodic_commit() -> None:
        while not stop_event.wait(COMMIT_INTERVAL_SECONDS):
            try:
                outputs_vol.commit()
                hf_cache_vol.commit()
                vllm_cache_vol.commit()
                print("[modal_train] Periodic volume commit succeeded.", flush=True)
            except Exception as exc:  # pragma: no cover - best-effort background sync
                print(f"[modal_train] Periodic volume commit warning: {exc}", flush=True)

    commit_thread = threading.Thread(target=_periodic_commit, daemon=True)
    commit_thread.start()

    start_ts = time.time()
    return_code = 1
    try:
        with log_path.open("a", encoding="utf-8") as log_file:
            log_file.write(f"\n=== Modal Run Started: {rendered_cmd} ===\n")
            log_file.flush()

            proc = subprocess.Popen(
                ["bash", "-lc", rendered_cmd],
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            )
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
                log_file.flush()
            return_code = proc.wait()
    finally:
        stop_event.set()
        commit_thread.join(timeout=10)
        outputs_vol.commit()
        hf_cache_vol.commit()
        vllm_cache_vol.commit()

    elapsed_sec = round(time.time() - start_ts, 2)
    summary: dict[str, object] = {
        "run_name": run_name,
        "output_dir": str(output_dir),
        "return_code": return_code,
        "elapsed_sec": elapsed_sec,
        "artifacts": sorted(p.name for p in output_dir.iterdir()),
    }
    print(f"[modal_train] Finished: {summary}")
    if return_code != 0:
        raise RuntimeError(f"Training command exited with code {return_code}; check {log_path}")
    return summary


@app.local_entrypoint()
def main(
    mode: str = "check",
    run_name: str = "modal_run",
    cmd: str = (
        "python3 -u experiments/exp5_grpo_sc_ablation/run.py "
        "--stage stage1 --steps 10 --eval-every 5 --eval-prompts 16 "
        "--output-dir {output_dir} --resume"
    ),
) -> None:
    """CLI entrypoint for `modal run scripts/modal_train.py`."""
    if mode == "check":
        result = gpu_check.remote()
        print("Check result:", result)
    elif mode == "train":
        result = run_training.remote(cmd=cmd, run_name=run_name)
        print("Train result:", result)
        print(
            f"\nPull outputs locally with:\n"
            f"  modal volume get mini-rl-outputs {run_name} ./modal_outputs/{run_name}"
        )
    else:
        raise ValueError(f"Unsupported --mode {mode!r}; expected 'check' or 'train'.")
