"""Experiment 10: Iterative Push to >=98% within <=100 Total Steps on the Immutable Exp9 Benchmark.

Strict Benchmark Rules:
  - Test set: EXACT immutable Exp9 256-problem uniform set (seed=seed+9001, [52, 51, 51, 51, 51]).
  - Val set:  EXACT immutable Exp9 128-problem uniform set (seed=seed+9002, [26, 26, 26, 25, 25]).
  - Train & SFT pools: strictly disjoint from (test_sigs | val_sigs), verified by runtime assertions.
  - Same prompt template, same compute_reward, same T=1.0 single-sample vLLM eval, same TIM (staleness=2, sigma=0.02).

Round 1 (2 parallel A100-80GB arms, strictly <=100 total optimizer steps each):
  - R1-A (exp10_r1a_pure_rl_adamw_b16): 0 SFT + 100 RL = 100 steps.
      Pure RL scaling: AdamW (lr=2e-5, warmup=5, cosine->0.10) + 4x prompts/step (16xG12=192)
      + relaxed KL tether (kl_beta=0.002) + SmoothErrorCurriculum + Smooth-Tail SC++.
  - R1-B (exp10_r1b_causal_mitm_sft25_rl75): 25 SFT + 75 RL = 100 steps.
      25 steps of zero-hindsight causal Meet-in-the-Middle search-trace SFT (bs=64, uniform disjoint pool)
      + 75 RL steps of AdamW (lr=1.5e-5) + 16xG12 + SmoothErrorCurriculum + Smooth-Tail SC++ (SFT-ref kl_beta=0.002).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP10_ORDER: list[str] = [
    "exp10_r1a_pure_rl_adamw_b16",
    "exp10_r1b_causal_mitm_sft25_rl75",
    "exp10_r2a_fwdv2_sft60_sgd40",
    "exp10_r2b_fwdv2_sft60_adamw40",
    "exp10_r3a_fwdv3_sft60_adamw40",
    "exp10_r3b_fwdv3_sft65_adamw35_lr35",
]


def build_exp10_variants(variant_cls: type[Any]) -> dict[str, Any]:
    """Build Experiment 10 candidate variants (all strictly aligned to Exp9 immutable eval/val)."""
    common_sc_pp = dict(
        base_method="grpo_dapo_sc_pp",
        reward_shaping="strict_fmt_overlong",
        reward_mode_override="group_std_raw",
        stop_strings=("</answer>",),
        kl_beta=0.002,
        entropy_coef=0.0,
        dynamic_sampling=True,
        dynamic_max_rounds=3,
        group_size=16,
        optimizer_kind="adamw",
        lr_schedule="cosine",
        lr_min_ratio=0.10,
        dr_grpo_norm=True,
        use_balanced_data=True,
        adaptive_curriculum=True,
        curriculum_kind="smooth_error",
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
    )
    return {
        "exp10_r1a_pure_rl_adamw_b16": variant_cls(
            key="exp10_r1a_pure_rl_adamw_b16",
            label="R1-A: Pure RL AdamW (8xG16, KL=2e-3)",
            lr=2e-5,
            warmup_steps=5,
            curriculum_every=20,
            sft_steps=0,
            **common_sc_pp,
        ),
        "exp10_r1b_causal_mitm_sft25_rl75": variant_cls(
            key="exp10_r1b_causal_mitm_sft25_rl75",
            label="R1-B: Causal-MITM SFT25 + RL75 (AdamW)",
            lr=1.5e-5,
            warmup_steps=3,
            curriculum_every=15,
            sft_steps=25,
            sft_lr=1e-4,
            sft_batch_size=64,
            sft_micro_batch_size=8,
            sft_style="causal_mitm",
            sft_uniform=True,
            sft_anchor_ref=True,
            **common_sc_pp,
        ),
        "exp10_r2a_fwdv2_sft60_sgd40": variant_cls(
            key="exp10_r2a_fwdv2_sft60_sgd40",
            label="R2-A: Forward-v2 SFT60 + SGD(4e-3) RL40",
            base_method="grpo_dapo_sc_pp",
            reward_shaping="strict_fmt_overlong",
            reward_mode_override="group_std_raw",
            stop_strings=("</answer>",),
            kl_beta=0.02,
            entropy_coef=0.0,
            dynamic_sampling=True,
            dynamic_max_rounds=2,
            group_size=16,
            optimizer_kind="sgd",
            lr=0.004,
            lr_schedule="cosine",
            lr_min_ratio=0.25,
            warmup_steps=3,
            dr_grpo_norm=True,
            use_balanced_data=True,
            adaptive_curriculum=True,
            curriculum_kind="smooth_error",
            curriculum_every=10,
            curriculum_prior=None,
            curriculum_eps=0.30,
            curriculum_min_w=0.06,
            curriculum_max_w=0.45,
            curriculum_step_gamma=0.10,
            curriculum_smoothing_alpha=1.0,
            curriculum_prior_power=1.0,
            curriculum_acc_ema=0.0,
            val_ratio=0.5,
            val_per_skill=None,
            sft_steps=60,
            sft_lr=1.5e-4,
            sft_batch_size=64,
            sft_micro_batch_size=8,
            sft_style="causal_forward_v2",
            sft_uniform=True,
            sft_anchor_ref=True,
        ),
        "exp10_r2b_fwdv2_sft60_adamw40": variant_cls(
            key="exp10_r2b_fwdv2_sft60_adamw40",
            label="R2-B: Forward-v2 SFT60 + AdamW(2.5e-6) RL40",
            base_method="grpo_dapo_sc_pp",
            reward_shaping="strict_fmt_overlong",
            reward_mode_override="group_std_raw",
            stop_strings=("</answer>",),
            kl_beta=0.02,
            entropy_coef=0.0,
            dynamic_sampling=True,
            dynamic_max_rounds=2,
            group_size=16,
            optimizer_kind="adamw",
            lr=2.5e-6,
            lr_schedule="cosine",
            lr_min_ratio=0.10,
            warmup_steps=4,
            dr_grpo_norm=True,
            use_balanced_data=True,
            adaptive_curriculum=True,
            curriculum_kind="smooth_error",
            curriculum_every=10,
            curriculum_prior=None,
            curriculum_eps=0.30,
            curriculum_min_w=0.06,
            curriculum_max_w=0.45,
            curriculum_step_gamma=0.10,
            curriculum_smoothing_alpha=1.0,
            curriculum_prior_power=1.0,
            curriculum_acc_ema=0.0,
            val_ratio=0.5,
            val_per_skill=None,
            sft_steps=60,
            sft_lr=1.5e-4,
            sft_batch_size=64,
            sft_micro_batch_size=8,
            sft_style="causal_forward_v2",
            sft_uniform=True,
            sft_anchor_ref=True,
        ),
        "exp10_r3a_fwdv3_sft60_adamw40": variant_cls(
            key="exp10_r3a_fwdv3_sft60_adamw40",
            label="R3-A: Forward-v3 SFT60 + AdamW(2.5e-6) RL40",
            base_method="grpo_dapo_sc_pp",
            reward_shaping="strict_fmt_overlong",
            reward_mode_override="group_std_raw",
            stop_strings=("</answer>",),
            kl_beta=0.02,
            entropy_coef=0.0,
            dynamic_sampling=True,
            dynamic_max_rounds=4,
            group_size=16,
            optimizer_kind="adamw",
            lr=2.5e-6,
            lr_schedule="cosine",
            lr_min_ratio=0.10,
            warmup_steps=4,
            dr_grpo_norm=True,
            use_balanced_data=True,
            adaptive_curriculum=True,
            curriculum_kind="smooth_error",
            curriculum_every=10,
            curriculum_prior=None,
            curriculum_eps=0.30,
            curriculum_min_w=0.06,
            curriculum_max_w=0.45,
            curriculum_step_gamma=0.10,
            curriculum_smoothing_alpha=1.0,
            curriculum_prior_power=1.0,
            curriculum_acc_ema=0.0,
            val_ratio=0.5,
            val_per_skill=None,
            sft_steps=60,
            sft_lr=1.5e-4,
            sft_batch_size=64,
            sft_micro_batch_size=8,
            sft_style="causal_forward_v3",
            sft_uniform=True,
            sft_anchor_ref=True,
        ),
        "exp10_r3b_fwdv3_sft65_adamw35_lr35": variant_cls(
            key="exp10_r3b_fwdv3_sft65_adamw35_lr35",
            label="R3-B: Forward-v3 SFT65 + AdamW(3.5e-6, KL=0.015) RL35",
            base_method="grpo_dapo_sc_pp",
            reward_shaping="strict_fmt_overlong",
            reward_mode_override="group_std_raw",
            stop_strings=("</answer>",),
            kl_beta=0.015,
            entropy_coef=0.0,
            dynamic_sampling=True,
            dynamic_max_rounds=4,
            group_size=16,
            optimizer_kind="adamw",
            lr=3.5e-6,
            lr_schedule="cosine",
            lr_min_ratio=0.10,
            warmup_steps=4,
            dr_grpo_norm=True,
            use_balanced_data=True,
            adaptive_curriculum=True,
            curriculum_kind="smooth_error",
            curriculum_every=10,
            curriculum_prior=None,
            curriculum_eps=0.30,
            curriculum_min_w=0.06,
            curriculum_max_w=0.45,
            curriculum_step_gamma=0.10,
            curriculum_smoothing_alpha=1.0,
            curriculum_prior_power=1.0,
            curriculum_acc_ema=0.0,
            val_ratio=0.5,
            val_per_skill=None,
            sft_steps=65,
            sft_lr=1.5e-4,
            sft_batch_size=64,
            sft_micro_batch_size=8,
            sft_style="causal_forward_v3",
            sft_uniform=True,
            sft_anchor_ref=True,
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse Experiment 10 CLI flags."""
    parser = argparse.ArgumentParser(
        description="Experiment 10: Push >=98% within <=100 total steps on immutable Exp9 256-test / 128-val benchmark."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--sample-steps", type=int, nargs="*", default=None)
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--eval-prompts", type=int, default=256)
    parser.add_argument("--val-prompts", type=int, default=128)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--num-operands", type=int, default=3)
    parser.add_argument("--max-number", type=int, default=25)
    parser.add_argument("--max-target", type=int, default=200)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--staleness", type=int, default=2)
    parser.add_argument("--weight-mismatch-sigma", type=float, default=0.02)
    parser.add_argument("--topk", type=int, default=128)
    parser.add_argument("--tis-max", type=float, default=2.0)
    parser.add_argument("--reward-mode", default="group_centered")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--vllm-dtype", default="float16", choices=["float16", "bfloat16"])
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    parser.add_argument("--max-model-len", type=int, default=768)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--results-filename", default="results.json")
    parser.add_argument("--plot-filename", default="plot.png")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run Experiment 10 arms on the immutable Exp9 uniform 256/128 benchmark."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP10_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp10_variants(VariantConfig)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp10: Push >=98% within <=100 Steps ({args.steps} RL Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, uniform-5stratum-256test-128val, "
            f"max_tok={args.max_new_tokens}, staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp10",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        dataset_mode="uniform_fresh",
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
