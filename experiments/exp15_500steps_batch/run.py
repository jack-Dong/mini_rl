"""Experiment 15: 500-Step Pure RL (0 SFT) Iso-Rollout Batch Shape Ablation (8xG16 vs 4xG32).

Built directly on top of Exp14 (calls=32 + non-leaking (dup)/(missing numbers) feedback +
all-fail process reward + direct (dup) penalty, ctx=1024, zero length penalty):
  - Exp15-A (`exp15_8x16_500s`): 8 prompts x 16 rollouts = 128 rollouts/step, 500 RL steps.
    Tests wider prompt diversity per gradient step to eliminate late-stage `addsub` SGD variance.
  - Exp15-B (`exp15_4x32_500s`): 4 prompts x 32 rollouts = 128 rollouts/step, 500 RL steps.
    Tests deeper per-prompt group exploration and sharper GRPO advantage baselines at the exact
    same 128-rollout/step budget.
Both arms share the identical 2000-problem uniform 5-stratum training pool (disjoint from the
immutable Exp9 256-problem test set and 128-problem val set), cosine LR decay down to
`lr_min_ratio=0.05` (`warmup_steps=10`), and periodic checkpointing (`--resume` safe).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP15_ORDER: list[str] = [
    "exp15_8x16_500s",
    "exp15_4x32_500s",
]


def _base_exp15_kwargs(max_tool_calls: int) -> dict[str, Any]:
    return dict(
        base_method="grpo_dapo_sc_pp",
        reward_shaping="strict_fmt_fail_process_faith_duppen",
        reward_mode_override="group_std_raw_fail_capped",
        stop_strings=("</answer>",),
        kl_beta=0.008,
        entropy_coef=0.0,
        dynamic_sampling=True,
        dynamic_max_rounds=3,
        sft_steps=0,
        optimizer_kind="sgd",
        lr=None,
        lr_schedule="cosine",
        lr_min_ratio=0.05,
        warmup_steps=10,
        dr_grpo_norm=True,
        use_balanced_data=True,
        adaptive_curriculum=True,
        curriculum_kind="smooth_error",
        curriculum_every=25,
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
    )


def build_exp15_variants(variant_cls: type[Any], max_tool_calls: int = 32) -> dict[str, Any]:
    """Build Exp15 500-step iso-rollout (128/step) batch-shape ablation variants."""
    common = _base_exp15_kwargs(max_tool_calls=max_tool_calls)
    return {
        "exp15_8x16_500s": variant_cls(
            key="exp15_8x16_500s",
            label="Exp15-A: 8×G16 (500步, Exp14配方 + lr_min=0.05, ctx=1024, 0 SFT)",
            num_prompts=8,
            group_size=16,
            **common,
        ),
        "exp15_4x32_500s": variant_cls(
            key="exp15_4x32_500s",
            label="Exp15-B: 4×G32 (500步, Exp14配方 + lr_min=0.05, ctx=1024, 0 SFT)",
            num_prompts=4,
            group_size=32,
            **common,
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse Experiment 15 CLI flags."""
    parser = argparse.ArgumentParser(
        description="Experiment 15: 500-Step Pure RL (0 SFT) Iso-Rollout Batch Ablation (8xG16 vs 4xG32)."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--sample-steps", type=int, nargs="*", default=[0, 100, 250, 499])
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--train-pool-size", type=int, default=2000)
    parser.add_argument("--eval-prompts", type=int, default=256)
    parser.add_argument("--val-prompts", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=1024)
    parser.add_argument("--max-tool-calls", type=int, default=32)
    parser.add_argument("--micro-batch-size", type=int, default=4)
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
    """Run Experiment 15 500-step batch-shape ablation on the immutable Exp9 benchmark."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP15_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp15_variants(VariantConfig, max_tool_calls=args.max_tool_calls)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp15: 500-Step Pure RL Batch Ablation 8xG16 vs 4xG32 ({args.steps} Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, calc-tool-TIR-duppen, uniform-5stratum-256test-128val, "
            f"max_tok={args.max_new_tokens}, calls={args.max_tool_calls}, staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp15",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        dataset_mode="uniform_fresh",
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
