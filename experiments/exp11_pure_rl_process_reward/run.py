"""Experiment 11: Pure RL (0 SFT) Controlled Ablation of Group-Fail-Gated Rule-Based Process Reward.

Strictly aligned to the immutable Exp9 uniform 256-test / 128-val benchmark (seed=0, 100 RL steps, 0 SFT):
  - Exp11-A (exp11_b1_fail_process): Exact 1-factor upgrade over Exp9 B1 (4xG16, SGD 0.01 cosine, SC++):
      Activates rule-based state-coverage + arithmetic-faithfulness process reward (cap=0.15, wrong_eqs==0 veto,
      std_floor=0.35) ONLY on all-fail groups (max(raw) <= 0.5) when dynamic sampling needs fallback slots.
  - Exp11-B (exp11_b1_fail_process_faith_b8): Same group-fail-gated process reward + solved arithmetic-faithfulness
      penalty (-0.08 * min(wrong_eqs, 3) on lucky-wrong-math solves) + 8xG16 (2x prompts/step).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP11_ORDER: list[str] = [
    "exp11_b1_fail_process",
    "exp11_b1_fail_process_faith_b8",
]


def build_exp11_variants(variant_cls: type[Any]) -> dict[str, Any]:
    """Build controlled pure-RL (0 SFT) process-reward variants matching Exp9 B1."""
    b1_base = dict(
        base_method="grpo_dapo_sc_pp",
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
    )
    return {
        "exp11_b1_fail_process": variant_cls(
            key="exp11_b1_fail_process",
            label="Exp11-A: B1 + 全组失败门控规则过程奖 (4×G16, 0 SFT)",
            reward_shaping="strict_fmt_overlong_fail_process",
            **b1_base,
        ),
        "exp11_b1_fail_process_faith_b8": variant_cls(
            key="exp11_b1_fail_process_faith_b8",
            label="Exp11-B: B1 + 门控过程奖 + 算术忠实惩罚 (8×G16, 0 SFT)",
            reward_shaping="strict_fmt_overlong_fail_process_faith",
            **b1_base,
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse Experiment 11 CLI flags."""
    parser = argparse.ArgumentParser(
        description="Experiment 11: Pure RL (0 SFT) Group-Fail-Gated Rule-Based Process Reward on Exp9 Benchmark."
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
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--micro-batch-size", type=int, default=8)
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
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    parser.add_argument("--max-model-len", type=int, default=768)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--results-filename", default="results.json")
    parser.add_argument("--plot-filename", default="plot.png")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run Experiment 11 pure-RL process-reward arms on the immutable Exp9 uniform 256/128 benchmark."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP11_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp11_variants(VariantConfig)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp11: Pure RL (0 SFT) Rule-Based Process Reward ({args.steps} Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, uniform-5stratum-256test-128val, "
            f"max_tok={args.max_new_tokens}, staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp11",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        dataset_mode="uniform_fresh",
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
