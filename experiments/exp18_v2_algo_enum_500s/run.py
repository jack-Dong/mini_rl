"""Experiment 18-v2: 500-Step 10-Gold Systematic Algo-TIR Scale-Up (Surgical Forensic Fixes).

Builds on Exp18's 100-step breakthrough (89.06% peak @ step 80, 87.50% final, 0/10 pure-text regression,
5x lower illegal-number calls) and fixes the 3 residual failure modes exposed by Exp18 step_100 forensics:
  1. Semantic stage headers (`AddSub / MulDiv / MulAdd / DivAdd / ParMul / ParDiv`) in 10 zero-leakage
     `ALGO_ENUM_V2_GOLD_SEEDS` instead of numbered `S1..S6` — eliminates `S7..S15` auto-increment stage
     drift while explicitly covering `a-b-c`, `a*b*c`, all `(u*v)/w`, complete `DivAdd` (`u/v+w`, `u/v-w`,
     `w-u/v`), and `ParDiv` (`(u±v)/w` & `c/(a-b)`).
  2. Direct negative shaping (`strict_fmt_fail_process_faith_duppen_nofake`) against model-fabricated
     unpaired `<out>` tags (root-causing the 2/10 `fake_out` failures in Exp18).
  3. Chunk-only `<calc>` parsing in `_vllm_generate_with_calc` so a malformed `<calc expr</calc>` never
     re-evaluates a stale prior `<calc>` into a 25-turn false `(dup)` death spiral.

Scales to 500 RL steps (8xG16, lr_min_ratio=0.05, warmup=10, eval_every=25, curriculum_every=25,
hint_nll_coef 0.05 -> 0.01 cosine annealing) on the immutable Exp9 256-test / 128-val benchmark to
compete directly against 500-step Pure RL Exp15-A (96.09%) and Exp17 (93.75%).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP18_V2_ORDER: list[str] = [
    "exp18_v2_algo_enum_500s",
]


def build_exp18_v2_variants(variant_cls: type[Any], max_tool_calls: int = 32) -> dict[str, Any]:
    """Build Exp18-v2 500-step 10-Gold Systematic Algo-TIR variant."""
    return {
        "exp18_v2_algo_enum_500s": variant_cls(
            key="exp18_v2_algo_enum_500s",
            label="Exp18-v2: 10金标 Algo-TIR v2 500步 (语义阶段+禁伪造<out>+NLL退火0.05→0.01, 8×G16)",
            base_method="grpo_dapo_sc_pp",
            reward_shaping="strict_fmt_fail_process_faith_duppen_nofake",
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
            warmup_steps=10,
            num_prompts=8,
            group_size=16,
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
            calc_invalid_feedback=True,
            gold_icl_bootstrap=True,
            gold_seed_set="algo_enum_v2",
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
    """Parse Experiment 18-v2 CLI flags."""
    parser = argparse.ArgumentParser(
        description="Experiment 18-v2: 500-Step 10-Gold Systematic Algo-TIR v2 (8xG16)."
    )
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--eval-every", type=int, default=25)
    parser.add_argument("--sample-steps", type=int, nargs="*", default=[0, 100, 250, 400, 499])
    parser.add_argument("--num-prompts", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=16)
    parser.add_argument("--train-pool-size", type=int, default=2000)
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
    parser.add_argument("--max-model-len", type=int, default=3072)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--results-filename", default="results.json")
    parser.add_argument("--plot-filename", default="plot.png")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Run Experiment 18-v2 on the immutable Exp9 uniform 5-stratum benchmark."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP18_V2_ORDER)

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp18_v2_variants(VariantConfig, max_tool_calls=args.max_tool_calls)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp18-v2: 10-Gold Algo-TIR v2 ({args.steps} Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, 10-gold-AlgoTIR-v2, uniform-5stratum-256test-128val, "
            f"max_tok={args.max_new_tokens}, calls={args.max_tool_calls}, staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp18v2",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        dataset_mode="uniform_fresh",
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
