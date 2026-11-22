"""Experiment 8: Controlled A/B Validation of First-Principles Smooth Error-Mass Curriculum.

Compares two strictly single-variable arms on fixed A100-SXM4-40GB (100 steps, seed=0),
both using the winning Exp7 stack (Zero-Floor Overlong Reward + Dr.GRPO + SGD Warmup-Cosine
+ Smooth-Tail SC++):

  - B0 (Baseline): Static Balanced Sampling (fixed eval prior [0.50, 0.125x4], no curriculum).
  - B1 (Treatment): Smooth Error-Mass Curriculum:
      * Every 20 steps on zero-leakage 60-problem val set, sets target distribution
        p*_k proportional to pi_k * e_hat_k (test distribution * Laplace-smoothed error)
        with universal simplex bounds [0.05, 0.60] (zero per-bucket hacks).
      * Every training iteration, takes one smooth gradient step:
        p^(t+1) = (1 - gamma) * p^(t) + gamma * p*  (gamma = 0.08).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP8_ORDER: list[str] = [
    "exp8_b0_static_sc_pp",
    "exp8_b1_smooth_err_sc_pp",
]

TEST_PRIOR_WEIGHTS: dict[str, float] = {
    "addsub": 0.50,
    "mul_flat": 0.125,
    "div_flat": 0.125,
    "mul_parens": 0.125,
    "div_parens": 0.125,
}


def build_exp8_variants(variant_cls: type[Any]) -> dict[str, Any]:
    """Build controlled A/B variants isolating SmoothErrorCurriculum on top of SC++."""
    common = dict(
        base_method="grpo_dapo_sc_pp",
        reward_shaping="strict_fmt_overlong",
        reward_mode_override="group_std_raw",
        stop_strings=("</answer>",),
        kl_beta=0.008,
        entropy_coef=0.0,
        dynamic_sampling=True,
        group_size=16,
        sft_steps=0,
        optimizer_kind="sgd",
        lr=None,
        lr_schedule="cosine",
        lr_min_ratio=0.25,
        warmup_steps=5,
        use_balanced_data=True,
        dr_grpo_norm=True,
    )
    return {
        "exp8_b0_static_sc_pp": variant_cls(
            key="exp8_b0_static_sc_pp",
            label="B0: Static Balanced (SC++)",
            adaptive_curriculum=False,
            **common,
        ),
        "exp8_b1_smooth_err_sc_pp": variant_cls(
            key="exp8_b1_smooth_err_sc_pp",
            label="B1: Smooth ErrorCurr (SC++)",
            adaptive_curriculum=True,
            curriculum_kind="smooth_error",
            curriculum_every=20,
            curriculum_prior=dict(TEST_PRIOR_WEIGHTS),
            curriculum_eps=0.30,
            curriculum_min_w=0.05,
            curriculum_max_w=0.60,
            curriculum_step_gamma=0.08,
            curriculum_smoothing_alpha=1.0,
            val_per_skill=12,
            **common,
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse Experiment 8 CLI flags aligned with Exp6/Exp7."""
    parser = argparse.ArgumentParser(
        description="Experiment 8: Static SC++ baseline vs Smooth Error-Mass Curriculum."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--sample-steps", type=int, nargs="*", default=None)
    parser.add_argument("--num-prompts", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--eval-prompts", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--num-operands", type=int, default=3)
    parser.add_argument("--max-number", type=int, default=25)
    parser.add_argument("--max-target", type=int, default=200)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=2.0)
    parser.add_argument("--staleness", type=int, default=2)
    parser.add_argument("--weight-mismatch-sigma", type=float, default=0.02)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--tis-max", type=float, default=2.0)
    parser.add_argument("--reward-mode", default="group_centered")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vllm-dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.22)
    parser.add_argument("--max-model-len", type=int, default=768)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--results-filename", default="results.json")
    parser.add_argument("--plot-filename", default="plot.png")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run Experiment 8 controlled A/B comparison."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP8_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp8_variants(VariantConfig)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp8: Static SC++ Baseline vs Smooth Error-Mass Curriculum ({args.steps} Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, balanced-5stratum, max_tok={args.max_new_tokens}, "
            f"staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp8",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
