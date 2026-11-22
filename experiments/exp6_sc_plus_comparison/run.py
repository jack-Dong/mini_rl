"""Experiment 6: Flagship Best Combo 100-step controlled A/B comparison of SC vs SC+."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

EXP6_ORDER: list[str] = [
    "best_combo_sc",
    "best_combo_sc_plus",
]


def build_exp6_variants(variant_cls: type[Any]) -> dict[str, Any]:
    """Build flagship Best Combo variants differing ONLY in SC vs SC+."""
    common = dict(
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
        warmup_steps=0,
        use_balanced_data=True,
    )
    return {
        "best_combo_sc": variant_cls(
            key="best_combo_sc",
            label="Best Combo + Orig SC",
            base_method="grpo_dapo_sc",
            **common,
        ),
        "best_combo_sc_plus": variant_cls(
            key="best_combo_sc_plus",
            label="Best Combo + SC+ (Box-Cap)",
            base_method="grpo_dapo_sc_plus",
            **common,
        ),
    }


def merge_shard_results(shard_paths: list[str], out_dir: Path, order: list[str]) -> None:
    """Merge single-method shard JSONs into unified Exp6 results.json and plot.png."""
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
            title_prefix="Exp6: Best Combo 100-Step Comparison (Orig SC vs SC+)",
        )
        print(f"Saved plot to {out_dir / 'plot.png'}", flush=True)
    except Exception as exc:
        print(f"Plot skipped ({exc})", flush=True)


def parse_args() -> argparse.Namespace:
    """Parse Experiment 6 CLI flags matching Exp5 flagship Best Combo defaults."""
    parser = argparse.ArgumentParser(description="Experiment 6: Best Combo 100-step SC vs SC+ comparison.")
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--methods", nargs="+", default=None)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--eval-every", type=int, default=20)
    parser.add_argument("--sample-steps", type=int, nargs="*", default=None)
    parser.add_argument("--num-prompts", type=int, default=4)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--eval-prompts", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--micro-batch-size", type=int, default=8)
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
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.25)
    parser.add_argument("--max-model-len", type=int, default=768)
    parser.add_argument("--enforce-eager", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    parser.add_argument("--results-filename", default="results.json")
    parser.add_argument("--plot-filename", default="plot.png")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--merge-parts", nargs="+", default=None)
    return parser.parse_args()


def main() -> None:
    """Run Exp6 SC vs SC+ comparison or merge sharded JSON outputs."""
    args = parse_args()
    if args.methods is None:
        args.methods = list(EXP6_ORDER)

    if args.merge_parts:
        merge_shard_results(args.merge_parts, Path(args.output_dir), EXP6_ORDER)
        return

    from src.vllm_suite import VariantConfig, run_vllm_suite

    variant_specs = build_exp6_variants(VariantConfig)
    run_vllm_suite(
        args=args,
        results_filename=args.results_filename,
        plot_filename=args.plot_filename,
        title_prefix=f"Exp6: Best Combo ({args.steps} Steps) — Orig SC vs SC+",
        engine_label=(
            f"vLLM V1 ({args.vllm_dtype}, balanced-5stratum, max_tok={args.max_new_tokens}, "
            f"staleness={args.staleness}, sigma={args.weight_mismatch_sigma})"
        ),
        log_prefix="Exp6",
        fp8_quant=False,
        noise_scale=args.weight_mismatch_sigma,
        balanced_data=True,
        variant_specs=variant_specs,
        resume=args.resume,
    )


if __name__ == "__main__":
    main()
