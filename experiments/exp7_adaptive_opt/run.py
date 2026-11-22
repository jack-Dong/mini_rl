"""Experiment 7: Staged Orthogonal Ablation (Overlong+Dr.GRPO+Cosine -> Grad Curriculum -> SC++)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP7_STAGE1_ORDER: list[str] = [
    "exp7_g1_stable",
    "exp7_g2_grad_curr",
    "exp7_g3_sc_pp",
]

EXP7_ALL_ORDER: list[str] = EXP7_STAGE1_ORDER + [
    "exp7_g4_sft_adapt",
]


def build_exp7_variants(variant_cls: type[Any]) -> dict[str, Any]:
    """Build staged orthogonal Exp7 variants anchored to Exp6 Best Combo."""
    base_common = dict(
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
    curr_kwargs = dict(
        adaptive_curriculum=True,
        curriculum_every=20,
        curriculum_eta=1.5,
        curriculum_decay=0.15,
        curriculum_eps=0.30,
        curriculum_min_w=0.06,
        curriculum_max_w=0.40,
        val_per_skill=12,
    )
    return {
        "exp7_g1_stable": variant_cls(
            key="exp7_g1_stable",
            label="G1: Overlong+DrGRPO+Cos (SC)",
            base_method="grpo_dapo_sc",
            adaptive_curriculum=False,
            **base_common,
        ),
        "exp7_g2_grad_curr": variant_cls(
            key="exp7_g2_grad_curr",
            label="G2: +GradCurriculum (SC)",
            base_method="grpo_dapo_sc",
            **base_common,
            **curr_kwargs,
        ),
        "exp7_g3_sc_pp": variant_cls(
            key="exp7_g3_sc_pp",
            label="G3: +GradCurriculum (SC++)",
            base_method="grpo_dapo_sc_pp",
            **base_common,
            **curr_kwargs,
        ),
        "exp7_g4_sft_adapt": variant_cls(
            key="exp7_g4_sft_adapt",
            label="G4: +15-Step Backward SFT",
            base_method="grpo_dapo_sc",
            sft_lr=5e-6,
            sft_backward_style=True,
            **{**base_common, "sft_steps": 15},
            **curr_kwargs,
        ),
    }


def merge_shard_results(shard_paths: list[str], out_dir: Path, order: list[str]) -> None:
    """Merge single-method shard JSONs into unified Exp7 results.json and plot.png."""
    payloads = [json.loads(Path(p).read_text(encoding="utf-8")) for p in shard_paths if Path(p).exists()]
    if not payloads:
        return
    merged_by_key: dict[str, dict[str, object]] = {}
    for pay in payloads:
        for res in pay.get("results", []):
            merged_by_key[str(res["method"])] = res

    ordered = [merged_by_key[k] for k in order if k in merged_by_key]
    for k, v in merged_by_key.items():
        if k not in order:
            ordered.append(v)

    base_args = dict(payloads[0].get("args", {}))
    base_args["methods"] = [str(r["method"]) for r in ordered]
    all_done = len(ordered) >= len(order) and all(bool(r.get("complete")) for r in ordered)

    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "results.json"
    out_json.write_text(
        json.dumps(
            {
                "status": "completed" if all_done else "running",
                "args": base_args,
                "engine_drift_probe": payloads[0].get("engine_drift_probe"),
                "results": ordered,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Merged {len(ordered)} variants into {out_json} (status={'completed' if all_done else 'running'})", flush=True)
    try:
        from src.vllm_suite import plot_vllm_results

        plot_vllm_results(
            ordered,
            out_dir / "plot.png",
            title_prefix="Exp7: Adaptive Curriculum & Smooth-Tail SC++ Ablation",
        )
        print(f"Saved plot to {out_dir / 'plot.png'}", flush=True)
    except Exception as exc:
        print(f"Plot skipped ({exc})", flush=True)


def parse_args() -> argparse.Namespace:
    """Parse Experiment 7 CLI flags aligned with Exp6 Best Combo defaults."""
    parser = argparse.ArgumentParser(description="Experiment 7: Staged optimization & gradient curriculum ablation.")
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
    parser.add_argument("--merge-parts", nargs="+", default=None)
    return parser.parse_args()


def main() -> None:
    """Run Exp7 staged ablation or merge sharded JSON outputs."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP7_STAGE1_ORDER)

    if args.merge_parts:
        merge_shard_results(args.merge_parts, Path(args.output_dir), EXP7_ALL_ORDER)
        return

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp7_variants(VariantConfig)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp7: Staged Optimization & Gradient Curriculum ({args.steps} Steps)",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, balanced-5stratum, max_tok={args.max_new_tokens}, "
            f"staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp7",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
