"""Experiment 12 (ctx=1024): Pure RL (0 SFT) Single-Step Calculator Tool (TIR) +/- Process Reward.

Strictly aligned to the immutable Exp9 uniform 256-test / 128-val benchmark (seed=0, 100 RL steps, 0 SFT),
scaling generation budget from 512 -> 1024 tokens (max_model_len=1536, max_tool_calls=12) to eliminate
the 70%-90% truncation bottleneck observed in Exp12 (512 tokens):
  - Exp12-1024-A (exp12_ctx1024_calc_tool_b1): Exact Exp12-A with max_new_tokens=1024, max_tool_calls=12.
  - Exp12-1024-B (exp12_ctx1024_calc_tool_process): Exact Exp12-B with max_new_tokens=1024, max_tool_calls=12.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP12_1024_ORDER: list[str] = [
    "exp12_ctx1024_calc_tool_b1",
    "exp12_ctx1024_calc_tool_process",
]


def build_exp12_ctx1024_variants(variant_cls: type[Any], max_tool_calls: int = 12) -> dict[str, Any]:
    """Build controlled pure-RL (0 SFT) calculator-tool TIR variants with 1024-token context."""
    common_tir = dict(
        base_method="grpo_dapo_sc_pp",
        stop_strings=("</answer>",),
        kl_beta=0.008,
        entropy_coef=0.0,
        dynamic_sampling=True,
        dynamic_max_rounds=3,
        group_size=16,
        sft_steps=0,
        optimizer_kind="sgd",
        lr=None,
        lr_schedule="cosine",
        lr_min_ratio=0.25,
        warmup_steps=5,
        dr_grpo_norm=True,
        use_balanced_data=True,
        adaptive_curriculum=True,
        curriculum_kind="smooth_error",
        curriculum_every=20,
        curriculum_prior=None,
        curriculum_eps=0.30,
        curriculum_min_w=0.06,
        curriculum_max_w=0.45,
        curriculum_step_gamma=0.08,
        curriculum_smoothing_alpha=1.0,
        curriculum_prior_power=1.0,
        curriculum_acc_ema=0.0,
        val_ratio=0.5,
        val_per_skill=None,
        calc_tool=True,
        max_tool_calls=int(max_tool_calls),
    )
    return {
        "exp12_ctx1024_calc_tool_b1": variant_cls(
            key="exp12_ctx1024_calc_tool_b1",
            label="Exp12-1024-A: B1 + 单步计算器 TIR (ctx=1024, 无长度惩罚, 4×G16, 0 SFT)",
            reward_shaping="strict_fmt",
            reward_mode_override="group_std_raw",
            **common_tir,
        ),
        "exp12_ctx1024_calc_tool_process": variant_cls(
            key="exp12_ctx1024_calc_tool_process",
            label="Exp12-1024-B: B1 + 单步计算器 TIR + 过程奖 (ctx=1024, 无长度惩罚, 4×G16, 0 SFT)",
            reward_shaping="strict_fmt_fail_process_faith",
            reward_mode_override="group_std_raw_fail_capped",
            **common_tir,
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse Experiment 12 (ctx=1024) CLI flags."""
    parser = argparse.ArgumentParser(
        description="Experiment 12 (ctx=1024): Pure RL (0 SFT) Calculator Tool TIR on Exp9 Benchmark."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--sample-steps", type=int, nargs="*", default=None)
    parser.add_argument("--num-prompts", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--eval-prompts", type=int, default=256)
    parser.add_argument("--val-prompts", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-tool-calls", type=int, default=12)
    parser.add_argument("--micro-batch-size", type=int, default=2)
    parser.add_argument("--num-operands", type=int, default=3)
    parser.add_argument("--max-number", type=int, default=25)
    parser.add_argument("--max-target", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--staleness", type=int, default=2)
    parser.add_argument("--weight-mismatch-sigma", type=float, default=0.02)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--tis-max", type=float, default=2.0)
    parser.add_argument("--reward-mode", default="group_centered")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vllm-dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.20)
    parser.add_argument("--max-model-len", type=int, default=1536)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--results-filename", default="results.json")
    parser.add_argument("--plot-filename", default="plot.png")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run Experiment 12 (ctx=1024) pure-RL calculator-tool arms on the immutable Exp9 256/128 benchmark."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP12_1024_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp12_ctx1024_variants(VariantConfig, max_tool_calls=args.max_tool_calls)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp12-1024: Pure RL (0 SFT) Calculator Tool TIR ctx={args.max_new_tokens} ({args.steps} Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, calc-tool-TIR, uniform-5stratum-256test-128val, "
            f"max_tok={args.max_new_tokens}, calls={args.max_tool_calls}, staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp12-1024",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        dataset_mode="uniform_fresh",
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
