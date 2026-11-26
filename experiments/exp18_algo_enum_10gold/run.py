"""Experiment 18: 10 Systematic Canonical Enumeration (Algo-TIR) Gold Seeds (Option B, 100-Step Fast Validation).

Tests replacing Exp17's 10 human-heuristic backward-chaining seeds with 10 zero-chatter,
zero-leakage systematic canonical enumeration TIR seeds (`ALGO_ENUM_GOLD_SEEDS`: Sort [a,b,c] ->
S1 add/sub -> S2 a*b*c & (u*v)/w covering *1 & (a/b)*c -> S3 u*v±w -> S4 u/v±w -> S5 (u±v)*w -> S6 (u±v)/w & w/(u±v)),
plus Option B forensic fixes from Exp17:
  1. Stage-0 bootstrap call budget widened (`gold_bootstrap_max_calls=16`, `gold_bootstrap_max_tool_calls=20`)
     so multi-stage S5/S6 systematic enumerations are preserved during ICL bootstrapping.
  2. Real-time `(invalid numbers)` environment feedback (`calc_invalid_feedback=True`) inside `<out>`
     to cut off out-of-set / over-used number hallucinations immediately.
  3. Cosine annealing of `hint_nll_coef` from `0.05 -> 0.01` (`hint_nll_coef_min=0.01`) so early steps
     lock in the systematic Algo-TIR skeleton while late steps let GRPO freely sharpen search coverage.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP18_ORDER: list[str] = [
    "exp18_algo_enum_10gold",
]


def build_exp18_variants(variant_cls: type[Any], max_tool_calls: int = 32) -> dict[str, Any]:
    """Build Exp18 10-Gold Systematic Algo-TIR variant (Option B)."""
    return {
        "exp18_algo_enum_10gold": variant_cls(
            key="exp18_algo_enum_10gold",
            label="Exp18: 10金标 系统完备枚举 Algo-TIR (OptionB: invalid反馈 + NLL退火0.05→0.01, 8×G16)",
            base_method="grpo_dapo_sc_pp",
            reward_shaping="strict_fmt_fail_process_faith_duppen",
            reward_mode_override="group_std_raw_fail_capped",
            stop_strings=("</answer>",),
            kl_beta=0.008,
            entropy_coef=0.0,
            dynamic_sampling=True,
            dynamic_max_rounds=3,
            sft_steps=0,
            sft_batch_size=8,
            sft_micro_batch_size=4,
            sft_anchor_ref=True,
            optimizer_kind="sgd",
            lr=None,
            lr_schedule="cosine",
            lr_min_ratio=0.05,
            warmup_steps=5,
            num_prompts=8,
            group_size=16,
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
            calc_invalid_feedback=True,
            gold_icl_bootstrap=True,
            gold_seed_set="algo_enum",
            gold_bootstrap_prompts=256,
            gold_bootstrap_group=8,
            gold_bootstrap_max_calls=16,
            gold_bootstrap_max_tool_calls=20,
            gold_sft_steps=20,
            gold_sft_lr=1.5e-5,
            hint_rl_enabled=True,
            hint_rl_group_size=8,
            hint_nll_coef=0.05,
            hint_nll_coef_min=0.01,
            hint_nll_batch_size=2,
            gold_mt_turns=2,
            gold_distill_mode="stitch_self_correct",
        ),
    }


def parse_args() -> argparse.Namespace:
    """Parse Experiment 18 CLI flags."""
    parser = argparse.ArgumentParser(
        description="Experiment 18: 10-Gold Systematic Canonical Enumeration Algo-TIR (Option B, 8xG16)."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--sample-steps", type=int, nargs="*", default=[0, 40, 80, 99])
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
    parser.add_argument("--max-model-len", type=int, default=2048)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--results-filename", default="results.json")
    parser.add_argument("--plot-filename", default="plot.png")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run Experiment 18 on the immutable Exp9 uniform 5-stratum benchmark."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP18_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp18_variants(VariantConfig, max_tool_calls=args.max_tool_calls)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp18: 10-Gold Systematic Algo-TIR Option B ({args.steps} Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, 10-gold-AlgoTIR-OptB, uniform-5stratum-256test-128val, "
            f"max_tok={args.max_new_tokens}, calls={args.max_tool_calls}, staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp18",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        dataset_mode="uniform_fresh",
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
