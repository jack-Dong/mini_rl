"""Measure intermediate 256-test accuracy trajectories during SFT warmstart for Exp10 (R1-B / R2 / R3)."""
from __future__ import annotations

import os

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from vllm import LLM

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.countdown import (
    build_sft_demonstration,
    build_uniform_dataset,
    format_messages,
)
from src.engine import build_prompt_ids_list, set_seed
from src.vllm_suite import vllm_evaluate_policy


SFT_ARMS: list[dict[str, Any]] = [
    {
        "key": "sft_r1b_causal_mitm",
        "label": "R1-B SFT: Causal-MITM (25步, lr=1e-4)",
        "style": "causal_mitm",
        "sft_steps": 25,
        "lr": 1e-4,
        "batch_size": 64,
        "micro_batch_size": 8,
        "eval_at": [0, 5, 10, 15, 20, 25],
    },
    {
        "key": "sft_r2_fwdv2",
        "label": "R2 SFT: Forward-v2 (60步, lr=1.5e-4)",
        "style": "causal_forward_v2",
        "sft_steps": 60,
        "lr": 1.5e-4,
        "batch_size": 64,
        "micro_batch_size": 8,
        "eval_at": [0, 5, 10, 15, 20, 30, 40, 50, 60],
    },
    {
        "key": "sft_r3b_fwdv3",
        "label": "R3-B SFT: Forward-v3 (65步, lr=1.5e-4)",
        "style": "causal_forward_v3",
        "sft_steps": 65,
        "lr": 1.5e-4,
        "batch_size": 64,
        "micro_batch_size": 8,
        "eval_at": [0, 5, 10, 15, 20, 30, 40, 50, 60, 65],
    },
]


def run_sft_arm(
    arm: dict[str, Any],
    base_state: dict[str, torch.Tensor],
    llm: LLM,
    vllm_dtype: torch.dtype,
    tokenizer: AutoTokenizer,
    eval_problems: list[Any],
    exclude_sigs: set[tuple[tuple[int, ...], int]],
    args: argparse.Namespace,
    device: torch.device,
) -> dict[str, Any]:
    """Run one SFT warmstart trajectory matching src/vllm_suite.py and eval at checkpoints."""
    set_seed(args.seed)
    t0 = time.time()
    sft_steps = int(arm["sft_steps"])
    batch_size = int(arm["batch_size"])
    micro_batch_size = int(arm["micro_batch_size"])
    lr = float(arm["lr"])
    style = str(arm["style"])
    eval_set = set(int(x) for x in arm["eval_at"])

    pool_size = (
        max(512, sft_steps * batch_size)
        if (sft_steps * batch_size) >= 1024
        else max(512, sft_steps * batch_size * 2)
    )
    sft_pool = build_uniform_dataset(
        pool_size,
        seed=args.seed + 5000,
        num_operands=3,
        max_number=25,
        max_target=200,
        exclude_sigs=exclude_sigs,
    )
    sft_sigs = {(tuple(sorted(p.numbers)), p.target) for p in sft_pool}
    assert len(sft_sigs & exclude_sigs) == 0, "Leakage between SFT pool and eval/val!"

    trainer = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
    ).to(device)
    trainer.load_state_dict({k: v.to(device=device, dtype=torch.bfloat16) for k, v in base_state.items()})

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    eos_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else pad_id
    opt = torch.optim.AdamW(trainer.parameters(), lr=lr, weight_decay=0.0)
    mb_sz = max(1, min(micro_batch_size, batch_size))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lr_lambda=lambda s: 0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / max(1, sft_steps)))),
    )

    history: list[dict[str, Any]] = []

    def _do_eval(step_idx: int, loss_val: float | None) -> None:
        trainer.eval()
        metrics: dict[str, float] = {}
        ev = vllm_evaluate_policy(
            llm=llm,
            trainer_model=trainer,
            vllm_dtype=vllm_dtype,
            eval_problems=eval_problems,
            eval_extra_problems=[],
            tokenizer=tokenizer,
            max_new_tokens=args.max_new_tokens,
            return_samples=False,
            stop_strings=("</answer>",),
            metrics_out=metrics,
        )
        rec: dict[str, Any] = {
            "sft_step": step_idx,
            "sft_loss": loss_val,
            "eval_reward": float(ev),
            "elapsed_sec": round(time.time() - t0, 1),
        }
        rec.update({k: float(v) for k, v in metrics.items()})
        history.append(rec)
        print(
            f"[SFT-Eval {arm['key']}] step={step_idx:2d}/{sft_steps} | "
            f"loss={(f'{loss_val:.4f}' if loss_val is not None else '   —  ')} | "
            f"eval={ev*100:5.2f}% ({round(ev*256):3d}/256) | "
            f"as={metrics.get('eval_skill_addsub', 0)*100:5.1f}% "
            f"mf={metrics.get('eval_skill_mul_flat', 0)*100:5.1f}% "
            f"df={metrics.get('eval_skill_div_flat', 0)*100:5.1f}% "
            f"mp={metrics.get('eval_skill_mul_parens', 0)*100:5.1f}% "
            f"dp={metrics.get('eval_skill_div_parens', 0)*100:5.1f}% | "
            f"fmt={metrics.get('eval_strict_fmt_rate', 0)*100:5.1f}%",
            flush=True,
        )
        trainer.train()

    if 0 in eval_set:
        _do_eval(0, None)

    trainer.train()
    for s_step in range(sft_steps):
        probs = [sft_pool[(s_step * batch_size + j) % len(sft_pool)] for j in range(batch_size)]
        seqs: list[list[int]] = []
        lbls: list[list[int]] = []
        for p in probs:
            demo = build_sft_demonstration(p, backward_style=False, style=style) or ""
            msgs = format_messages(p)
            p_ids = build_prompt_ids_list([p], tokenizer)[0]
            try:
                full = list(
                    tokenizer.apply_chat_template(
                        msgs + [{"role": "assistant", "content": demo}],
                        add_generation_prompt=False,
                        tokenize=True,
                        return_dict=False,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                full = list(
                    tokenizer.apply_chat_template(
                        msgs + [{"role": "assistant", "content": demo}],
                        add_generation_prompt=False,
                        tokenize=True,
                        return_dict=False,
                    )
                )
            if full[: len(p_ids)] != p_ids:
                ans_ids = tokenizer.encode(demo, add_special_tokens=False) + [eos_id]
                full = p_ids + ans_ids
            lbl = [-100] * len(p_ids) + full[len(p_ids) :]
            seqs.append(full)
            lbls.append(lbl)

        total_sup_tokens = max(1, sum(sum(1 for t in l if t != -100) for l in lbls))
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for mb_start in range(0, len(seqs), mb_sz):
            mb_seqs = seqs[mb_start : mb_start + mb_sz]
            mb_lbls = lbls[mb_start : mb_start + mb_sz]
            cur_bs = len(mb_seqs)
            max_len = max(len(s) for s in mb_seqs)
            input_ids = torch.full((cur_bs, max_len), pad_id, dtype=torch.long, device=device)
            attn_mask = torch.zeros((cur_bs, max_len), dtype=torch.long, device=device)
            labels = torch.full((cur_bs, max_len), -100, dtype=torch.long, device=device)
            for i, (s, l) in enumerate(zip(mb_seqs, mb_lbls)):
                input_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
                attn_mask[i, : len(s)] = 1
                labels[i, : len(l)] = torch.tensor(l, dtype=torch.long, device=device)
            pos_ids = (attn_mask.cumsum(dim=-1) - 1).clamp_min(0)
            mb_sup = max(1, sum(sum(1 for t in l if t != -100) for l in mb_lbls))
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                out = trainer(
                    input_ids=input_ids,
                    attention_mask=attn_mask,
                    position_ids=pos_ids,
                    labels=labels,
                    use_cache=False,
                )
            weight = float(mb_sup) / float(total_sup_tokens)
            scaled = out.loss * weight
            scaled.backward()
            step_loss += float(out.loss.item()) * weight
            del out, scaled, input_ids, attn_mask, labels, pos_ids
        torch.nn.utils.clip_grad_norm_(trainer.parameters(), max_norm=1.0)
        opt.step()
        sched.step()

        done_step = s_step + 1
        if done_step in eval_set:
            _do_eval(done_step, float(step_loss))
        else:
            history.append({"sft_step": done_step, "sft_loss": float(step_loss)})

    elapsed = round(time.time() - t0, 1)
    del trainer, opt, sched
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "key": arm["key"],
        "label": arm["label"],
        "style": style,
        "sft_steps": sft_steps,
        "lr": lr,
        "batch_size": batch_size,
        "pool_size": len(sft_pool),
        "elapsed_sec": elapsed,
        "history": history,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.30)
    parser.add_argument("--max-model-len", type=int, default=768)
    parser.add_argument("--output-dir", default=str(Path(__file__).resolve().parent))
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "sft_progress.json"

    eval_problems = build_uniform_dataset(256, seed=args.seed + 9001, num_operands=3, max_number=25, max_target=200)
    eval_sigs = {(tuple(sorted(p.numbers)), p.target) for p in eval_problems}
    val_problems = build_uniform_dataset(
        128, seed=args.seed + 9002, num_operands=3, max_number=25, max_target=200, exclude_sigs=eval_sigs
    )
    exclude_sigs = eval_sigs | {(tuple(sorted(p.numbers)), p.target) for p in val_problems}

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    vllm_dtype = torch.float16
    llm = LLM(
        model=args.model_id,
        dtype="float16",
        max_model_len=args.max_model_len,
        gpu_memory_utilization=args.gpu_memory_utilization,
        enable_prefix_caching=False,
        seed=args.seed,
        disable_log_stats=True,
    )

    base_model = AutoModelForCausalLM.from_pretrained(
        args.model_id, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    base_state = {k: v.detach().cpu().clone() for k, v in base_model.state_dict().items()}
    del base_model
    gc.collect()

    results: list[dict[str, Any]] = []
    for arm in SFT_ARMS:
        res = run_sft_arm(
            arm=arm,
            base_state=base_state,
            llm=llm,
            vllm_dtype=vllm_dtype,
            tokenizer=tokenizer,
            eval_problems=eval_problems,
            exclude_sigs=exclude_sigs,
            args=args,
            device=device,
        )
        results.append(res)
        out_path.write_text(
            json.dumps(
                {
                    "status": "running" if len(results) < len(SFT_ARMS) else "completed",
                    "eval_prompts": 256,
                    "seed": args.seed,
                    "arms": results,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
    print(f"Saved SFT progress trajectories to {out_path}", flush=True)


if __name__ == "__main__":
    main()
