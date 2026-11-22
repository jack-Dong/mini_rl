"""Experiment 9: Controlled A/B Validation of First-Principles Smooth Error-Mass Curriculum
on a Brand-New Strictly-Disjoint Uniform-Per-Bucket Benchmark (Test=256, Val=128, Train=1000).

Discards all legacy test sets (Exp1-Exp8). All three splits are uniform across the 5 skill strata
(addsub, mul_flat, div_flat, mul_parens, div_parens) with runtime-verified zero signature overlap:
  - Test set:  256 problems (52/51/51/51/51, seed=seed+9001)
  - Val set:   128 problems (26/26/26/25/25, seed=seed+9002)
  - Train set: 1000+ problems (200x5, seed=seed+9003)

Compares two strictly single-variable arms on fixed A100-SXM4-40GB (100 steps, seed=0),
both using the winning stack (Zero-Floor Overlong Reward + Dr.GRPO + SGD Warmup-Cosine + Smooth-Tail SC++):
  - B0 (Baseline):  Static Uniform Sampling (matching uniform test distribution pi ~ [0.20x5]).
  - B1 (Treatment): Smooth Error-Mass Curriculum:
      * Every 20 steps on the independent 128-problem uniform val set (25-26/bucket),
        recomputes target distribution p* from empirical test prior pi_k * Laplace-smoothed error e_hat_k
        with proportional floor (floor_eps=0.30) + universal simplex floor [0.06, 0.45].
      * Every training iteration takes one smooth gradient step:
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

EXP9_ORDER: list[str] = [
    "exp9_base_best_combo",
    "exp9_b_minus1_unbucketed_sc_pp",
    "exp9_b0_static_uniform_sc_pp",
    "exp9_b1_smooth_err_uniform_sc_pp",
]


def build_exp9_variants(variant_cls: type[Any]) -> dict[str, Any]:
    """Build controlled 4-arm ladder (Exp5 Best Combo Base -> Unbucketed B-1 -> Static Uniform B0 -> Smooth ErrorCurr B1)."""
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
        dr_grpo_norm=True,
    )
    return {
        "exp9_base_best_combo": variant_cls(
            key="exp9_base_best_combo",
            label="Base: Exp5 Best Combo (原版 SC)",
            base_method="grpo_dapo_sc",
            reward_shaping="strict_fmt",
            reward_mode_override=None,
            stop_strings=("</answer>",),
            kl_beta=0.008,
            entropy_coef=0.0,
            dynamic_sampling=True,
            group_size=16,
            sft_steps=0,
            optimizer_kind="sgd",
            lr=None,
            lr_schedule="constant",
            warmup_steps=0,
            dr_grpo_norm=False,
            use_balanced_data=True,
            adaptive_curriculum=False,
        ),
        "exp9_b_minus1_unbucketed_sc_pp": variant_cls(
            key="exp9_b_minus1_unbucketed_sc_pp",
            label="B-1: Unbucketed Raw (SC++)",
            use_balanced_data=False,
            adaptive_curriculum=False,
            **common,
        ),
        "exp9_b0_static_uniform_sc_pp": variant_cls(
            key="exp9_b0_static_uniform_sc_pp",
            label="B0: Static Uniform (SC++)",
            use_balanced_data=True,
            adaptive_curriculum=False,
            **common,
        ),
        "exp9_b1_smooth_err_uniform_sc_pp": variant_cls(
            key="exp9_b1_smooth_err_uniform_sc_pp",
            label="B1: Smooth ErrorCurr (SC++)",
            use_balanced_data=True,
            adaptive_curriculum=True,
            curriculum_kind="smooth_error",
            curriculum_every=20,
            curriculum_prior=None,  # Auto-inferred from the uniform 256-problem test distribution (~0.20x5)
            curriculum_eps=0.30,  # 30% proportional floor (=6% per bucket) + 70% error-weighted mass
            curriculum_min_w=0.06,  # Universal minimum floor quota per bucket
            curriculum_max_w=0.45,
            curriculum_step_gamma=0.08,
            curriculum_smoothing_alpha=1.0,
            curriculum_prior_power=1.0,
            curriculum_acc_ema=0.0,
            val_ratio=0.5,
            val_per_skill=None,
            **common,
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse Experiment 9 CLI flags (fresh uniform 256 test / 128 val benchmark)."""
    parser = argparse.ArgumentParser(
        description="Experiment 9: Uniform 256-test / 128-val Static SC++ vs Smooth Error-Mass Curriculum."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--sample-steps", type=int, nargs="*", default=None)
    parser.add_argument("--num-prompts", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--eval-prompts", type=int, default=256)
    parser.add_argument("--val-prompts", type=int, default=128)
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
    """Run Experiment 9 controlled A/B comparison on fresh uniform 256/128/1000 splits."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP9_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp9_variants(VariantConfig)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=(
            f"Exp9: Uniform 256-Test / 128-Val Static SC++ vs Smooth ErrorCurr ({args.steps} Steps)"
        ),
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, uniform-5stratum-256test-128val, "
            f"max_tok={args.max_new_tokens}, staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp9",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        dataset_mode="uniform_fresh",
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
