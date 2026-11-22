"""Experiment 7 Stage 2: Target-Prior Anchored Gradient Curriculum + Smooth-Tail SC++ (+ Backward SFT)."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP7_STAGE2_ORDER: list[str] = [
    "exp7_g4_prior_sc_pp",
    "exp7_g5_prior_sft",
]

TARGET_PRIOR_WEIGHTS: dict[str, float] = {
    "addsub": 0.50,
    "mul_flat": 0.125,
    "div_flat": 0.125,
    "mul_parens": 0.125,
    "div_parens": 0.125,
}

TARGET_MIN_WEIGHTS: dict[str, float] = {
    "addsub": 0.30,
    "mul_flat": 0.08,
    "div_flat": 0.08,
    "mul_parens": 0.08,
    "div_parens": 0.08,
}

TARGET_MAX_WEIGHTS: dict[str, float] = {
    "addsub": 0.55,
    "mul_flat": 0.30,
    "div_flat": 0.30,
    "mul_parens": 0.30,
    "div_parens": 0.30,
}


def build_exp7_stage2_variants(variant_cls: type[Any]) -> dict[str, Any]:
    """Build Exp7 Stage 2 variants anchored to the winning Stage 1 G3 (Smooth-Tail SC++) stack."""
    base_common = dict(
        reward_shaping="strict_fmt_overlong",
        reward_mode_override="group_std_raw",
        stop_strings=("</answer>",),
        kl_beta=0.008,
        entropy_coef=0.0,
        dynamic_sampling=True,
        group_size=16,
        optimizer_kind="sgd",
        lr=None,
        lr_schedule="cosine",
        lr_min_ratio=0.25,
        warmup_steps=5,
        use_balanced_data=True,
        dr_grpo_norm=True,
        adaptive_curriculum=True,
        curriculum_every=20,
        curriculum_eta=1.5,
        curriculum_decay=0.40,
        curriculum_eps=0.30,
        curriculum_min_w=0.08,
        curriculum_max_w=0.55,
        curriculum_prior=dict(TARGET_PRIOR_WEIGHTS),
        curriculum_min_weights=dict(TARGET_MIN_WEIGHTS),
        curriculum_max_weights=dict(TARGET_MAX_WEIGHTS),
        val_per_skill=12,
    )
    return {
        "exp7_g4_prior_sc_pp": variant_cls(
            key="exp7_g4_prior_sc_pp",
            label="G4: TargetPrior-GradCurr (SC++)",
            base_method="grpo_dapo_sc_pp",
            sft_steps=0,
            **base_common,
        ),
        "exp7_g5_prior_sft": variant_cls(
            key="exp7_g5_prior_sft",
            label="G5: G4 + 15-Step Backward SFT",
            base_method="grpo_dapo_sc_pp",
            sft_steps=15,
            sft_lr=5e-6,
            sft_backward_style=True,
            sft_anchor_ref=True,
            **base_common,
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse Experiment 7 Stage 2 CLI flags aligned with Stage 1."""
    parser = argparse.ArgumentParser(
        description="Experiment 7 Stage 2: Target-prior gradient curriculum + SC++ (+ backward SFT)."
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
    """Run Experiment 7 Stage 2 (G4 & G5)."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP7_STAGE2_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp7_stage2_variants(VariantConfig)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp7 Stage 2: Target-Prior Curriculum + SC++ ({args.steps} Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, balanced-5stratum, max_tok={args.max_new_tokens}, "
            f"staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp7-S2",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
