"""Experiment 14: Pure RL (0 SFT) Calculator TIR (calls=32 + Feedback + Process) + Direct (dup) Penalty.

Strict 1-factor upgrade on top of Exp13-B (82.42%, 211/256, strict_fmt=89.5%, 0% fake <out>, 0% 2-num):
  - Exp13-B forensics showed 18/20 failures still triggered `(dup)</out>` (avg 5.5 duplicate calls, avg 22.8
    total calls, 12/20 truncated at 1024 tokens) because `(dup)` was text-only feedback with zero GRPO
    reward differential on mixed groups.
  - Exp14-A (`exp14_tir_calls32_feedback_duppen`) adds a direct per-`(dup)` reward penalty on BOTH solved
    (`-0.05 * min(n_dup, 5)`, floored at 0.55) and failed (`-0.03 * min(n_dup, 5)`, range [-0.15, 0.0])
    trajectories, plus the same `-0.03 * min(n_dup, 5)` deduction inside all-fail process scores, while
    keeping ZERO length penalty and 100% identical hyperparameters to Exp13-B.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP14_ORDER: list[str] = [
    "exp14_tir_calls32_feedback_duppen",
]


def build_exp14_variants(variant_cls: type[Any], max_tool_calls: int = 32) -> dict[str, Any]:
    """Build Exp14 single-arm pure-RL calculator-tool TIR with direct (dup) penalty."""
    return {
        "exp14_tir_calls32_feedback_duppen": variant_cls(
            key="exp14_tir_calls32_feedback_duppen",
            label="Exp14: 计算器 TIR (Exp13-B + (dup) 直接惩罚, calls=32, ctx=1024, 0 SFT)",
            base_method="grpo_dapo_sc_pp",
            reward_shaping="strict_fmt_fail_process_faith_duppen",
            reward_mode_override="group_std_raw_fail_capped",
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
            calc_feedback=True,
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse Experiment 14 CLI flags."""
    parser = argparse.ArgumentParser(
        description="Experiment 14: Pure RL (0 SFT) Calculator TIR (Exp13-B + direct (dup) penalty) on Exp9 Benchmark."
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
    parser.add_argument("--max-tool-calls", type=int, default=32)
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
    """Run Experiment 14 single-arm pure-RL calculator-tool experiment on the immutable Exp9 benchmark."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP14_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp14_variants(VariantConfig, max_tool_calls=args.max_tool_calls)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp14: Pure RL (0 SFT) Calculator TIR + (dup) Penalty ({args.steps} Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, calc-tool-TIR-duppen, uniform-5stratum-256test-128val, "
            f"max_tok={args.max_new_tokens}, calls={args.max_tool_calls}, staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp14",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        dataset_mode="uniform_fresh",
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
