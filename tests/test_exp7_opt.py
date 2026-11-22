"""Unit tests for Exp7 optimizations: GradientBucketCurriculum, overlong reward, dataset disjointness, and SC++."""
from __future__ import annotations

import math
import random
import unittest

from src.countdown import (
    SKILL_STRATA,
    CountdownProblem,
    build_balanced_dataset,
    build_dataset,
    build_sft_demonstration,
    build_uniform_dataset,
    build_uniform_skill_dataset,
    classify_problem_skill,
    compute_shaped_reward,
)
from src.curriculum import (
    GradientBucketCurriculum,
    SmoothErrorCurriculum,
    partition_problems_by_skill,
    project_bounded_simplex,
)

try:
    import torch
    from src.losses import METHODS, ISCorrection, score_centering_loss

    HAS_TORCH = True
except ModuleNotFoundError:
    HAS_TORCH = False


class TestExp7CurriculumAndReward(unittest.TestCase):
    def test_bounded_simplex_projection(self) -> None:
        p = project_bounded_simplex([0.9, 0.01, 0.01, 0.01, 0.07], min_w=0.06, max_w=0.40)
        self.assertAlmostEqual(sum(p), 1.0, places=6)
        for x in p:
            self.assertGreaterEqual(x, 0.06 - 1e-6)
            self.assertLessEqual(x, 0.40 + 1e-6)

    def test_gradient_bucket_curriculum_updates_weak_buckets_up(self) -> None:
        curr = GradientBucketCurriculum(eta=1.5, decay=0.15, eps=0.30, min_w=0.06, max_w=0.40)
        w0 = curr.weight_dict()
        self.assertAlmostEqual(sum(w0.values()), 1.0, places=6)

        accs = {
            "addsub": 0.92,
            "mul_flat": 0.75,
            "div_flat": 0.50,
            "mul_parens": 0.25,
            "div_parens": 0.20,
        }
        w1 = curr.update(accs)
        self.assertAlmostEqual(sum(w1.values()), 1.0, places=6)
        for v in w1.values():
            self.assertGreaterEqual(v, 0.06 - 1e-6)
            self.assertLessEqual(v, 0.40 + 1e-6)
        # Weakest bucket must receive strictly higher weight than strongest bucket
        self.assertGreater(w1["div_parens"], w1["mul_parens"])
        self.assertGreater(w1["mul_parens"], w1["addsub"])
        self.assertLess(w1["addsub"], 0.20)

        # Round-trip checkpoint serialization
        st = curr.state_dict()
        curr2 = GradientBucketCurriculum(eta=1.5, decay=0.15, eps=0.30, min_w=0.06, max_w=0.40)
        curr2.load_state_dict(st)
        self.assertEqual(curr2.weight_dict(), w1)

    def test_target_prior_anchored_curriculum_protects_addsub_and_rebounds(self) -> None:
        prior = {"addsub": 0.50, "mul_flat": 0.125, "div_flat": 0.125, "mul_parens": 0.125, "div_parens": 0.125}
        min_w = {"addsub": 0.30, "mul_flat": 0.08, "div_flat": 0.08, "mul_parens": 0.08, "div_parens": 0.08}
        max_w = {"addsub": 0.55, "mul_flat": 0.30, "div_flat": 0.30, "mul_parens": 0.30, "div_parens": 0.30}
        curr = GradientBucketCurriculum(
            eta=1.5,
            decay=0.40,
            eps=0.30,
            prior_weights=prior,
            min_weights=min_w,
            max_weights=max_w,
        )
        # Starts exactly at target prior
        w0 = curr.weight_dict()
        for k, v in prior.items():
            self.assertAlmostEqual(w0[k], v, places=5)

        # Even when addsub is mastered (95%) and hard buckets struggle, addsub stays >= 0.30
        w1 = curr.update({
            "addsub": 0.95,
            "mul_flat": 0.55,
            "div_flat": 0.15,
            "mul_parens": 0.10,
            "div_parens": 0.15,
        })
        self.assertAlmostEqual(sum(w1.values()), 1.0, places=6)
        self.assertGreaterEqual(w1["addsub"], 0.30 - 1e-6)
        self.assertLess(w1["addsub"], 0.42)
        self.assertGreater(w1["mul_parens"], 0.16)
        for k in prior:
            self.assertGreaterEqual(w1[k], min_w[k] - 1e-6)
            self.assertLessEqual(w1[k], max_w[k] + 1e-6)

        # If addsub dips to 55% while hard buckets improve, addsub rebounds immediately above 0.40
        w2 = curr.update({
            "addsub": 0.55,
            "mul_flat": 0.70,
            "div_flat": 0.75,
            "mul_parens": 0.65,
            "div_parens": 0.70,
        })
        self.assertGreater(w2["addsub"], w1["addsub"])
        self.assertGreater(w2["addsub"], 0.40)

    def test_smooth_error_curriculum_first_principles_and_gradual_per_iter(self) -> None:
        prior = {"addsub": 0.50, "mul_flat": 0.125, "div_flat": 0.125, "mul_parens": 0.125, "div_parens": 0.125}
        curr = SmoothErrorCurriculum(
            target_prior=prior,
            val_n_per_bucket=12,
            smoothing_alpha=1.0,
            floor_eps=0.30,
            step_gamma=0.08,
            min_w=0.05,
            max_w=0.60,
        )
        # Before first val update, step_iter keeps weights exactly at test prior
        for k, v in prior.items():
            self.assertAlmostEqual(curr.weight_dict()[k], v, places=6)
        self.assertEqual(curr.step_iter(), curr.weight_dict())

        # Validation #1: addsub saturated (100%), div struggling -> target drops addsub cleanly
        # while guaranteeing proportional floor >= 0.30 * pi_k (and universal min_w >= 0.05),
        # WITHOUT jumping live weights immediately on update()
        w_before = curr.weight_dict()
        w_after_update = curr.update({
            "addsub": 1.0,
            "mul_flat": 8 / 12,
            "div_flat": 2 / 12,
            "mul_parens": 8 / 12,
            "div_parens": 3 / 12,
        })
        self.assertEqual(w_after_update, w_before)  # zero instantaneous jump!
        tgt1 = curr.target_dict()
        for k, pi_k in prior.items():
            self.assertGreaterEqual(tgt1[k], max(0.05, 0.30 * pi_k) - 1e-6)
        self.assertLess(tgt1["addsub"], 0.25)
        self.assertGreater(tgt1["div_flat"], 0.23)
        self.assertAlmostEqual(sum(tgt1.values()), 1.0, places=6)

        # Gradual per-iter updates glide monotonically toward target without jumping
        prev_as = curr.weight_dict()["addsub"]
        for _ in range(20):
            w_now = curr.step_iter()
            self.assertAlmostEqual(sum(w_now.values()), 1.0, places=6)
            self.assertLess(w_now["addsub"], prev_as)
            self.assertGreater(w_now["addsub"], tgt1["addsub"])
            prev_as = w_now["addsub"]
        # After 20 iters at gamma=0.08, addsub glides smoothly to ~28% (never drops abruptly)
        self.assertGreater(prev_as, 0.24)
        self.assertLess(prev_as, 0.31)

        # Validation #2: if addsub dips to 50% while hard buckets are at 67%, target automatically rescues addsub (>50%)
        curr.update({
            "addsub": 0.50,
            "mul_flat": 8 / 12,
            "div_flat": 8 / 12,
            "mul_parens": 6 / 12,
            "div_parens": 6 / 12,
        })
        self.assertGreater(curr.target_dict()["addsub"], 0.50)

        # Validation #3: equal accuracies recover exact test prior pi
        curr.update({k: 0.5 for k in prior})
        for k, v in prior.items():
            self.assertAlmostEqual(curr.target_dict()[k], v, places=5)

        # Checkpoint round-trip
        st = curr.state_dict()
        curr2 = SmoothErrorCurriculum(target_prior=prior)
        curr2.load_state_dict(st)
        self.assertEqual(curr2.weight_dict(), curr.weight_dict())
        self.assertEqual(curr2.target_dict(), curr.target_dict())

    def test_uniform_256_test_128_val_strict_3way_isolation(self) -> None:
        """Exp9 benchmark: 256 uniform test + 128 uniform val + 1000 uniform train are strictly disjoint."""
        test_probs = build_uniform_dataset(256, seed=9001)
        self.assertEqual(len(test_probs), 256)
        test_sigs = {(tuple(sorted(p.numbers)), p.target) for p in test_probs}
        self.assertEqual(len(test_sigs), 256)
        test_counts = {s: len(v) for s, v in partition_problems_by_skill(test_probs).items()}
        self.assertEqual(test_counts, {"addsub": 52, "mul_flat": 51, "div_flat": 51, "mul_parens": 51, "div_parens": 51})

        val_probs = build_uniform_dataset(128, seed=9002, exclude_sigs=test_sigs)
        self.assertEqual(len(val_probs), 128)
        val_sigs = {(tuple(sorted(p.numbers)), p.target) for p in val_probs}
        self.assertEqual(len(val_sigs), 128)
        self.assertEqual(len(val_sigs & test_sigs), 0)
        val_counts = {s: len(v) for s, v in partition_problems_by_skill(val_probs).items()}
        self.assertEqual(val_counts, {"addsub": 26, "mul_flat": 26, "div_flat": 26, "mul_parens": 25, "div_parens": 25})

        train_probs = build_uniform_dataset(1000, seed=9003, exclude_sigs=test_sigs | val_sigs)
        self.assertEqual(len(train_probs), 1000)
        train_sigs = {(tuple(sorted(p.numbers)), p.target) for p in train_probs}
        self.assertEqual(len(train_sigs), 1000)
        self.assertEqual(len(train_sigs & test_sigs), 0)
        self.assertEqual(len(train_sigs & val_sigs), 0)
        train_counts = {s: len(v) for s, v in partition_problems_by_skill(train_probs).items()}
        self.assertEqual(train_counts, {s: 200 for s in SKILL_STRATA})

        # SmoothErrorCurriculum on uniform 256-test prior & 128-val per-bucket counts
        prior = {s: test_counts[s] / len(test_probs) for s in SKILL_STRATA}
        curr = SmoothErrorCurriculum(
            target_prior=prior,
            val_n_per_bucket=val_counts,
            smoothing_alpha=1.0,
            floor_eps=0.30,
            step_gamma=0.08,
            min_w=0.06,
            max_w=0.45,
        )
        curr.update({
            "addsub": 25 / 26,
            "mul_flat": 18 / 26,
            "div_flat": 6 / 26,
            "mul_parens": 12 / 25,
            "div_parens": 5 / 25,
        })
        tgt = curr.target_dict()
        # Weakest buckets (div_parens, div_flat) get highest target weight; strongest (addsub) stays >= 6% floor
        self.assertGreater(tgt["div_parens"], tgt["mul_parens"])
        self.assertGreater(tgt["div_flat"], tgt["mul_flat"])
        self.assertGreaterEqual(tgt["addsub"], 0.06 - 1e-6)
        self.assertAlmostEqual(sum(tgt.values()), 1.0, places=6)

    def test_train_val_eval_strict_disjointness(self) -> None:
        orig_eval = build_dataset(64, seed=1000)
        orig_sigs = {(tuple(sorted(p.numbers)), p.target) for p in orig_eval}
        bal_eval = build_balanced_dataset(128, seed=2000, exclude_sigs=orig_sigs)
        eval_sigs = orig_sigs | {(tuple(sorted(p.numbers)), p.target) for p in bal_eval}

        val_probs = build_uniform_skill_dataset(per_skill=12, seed=3000, exclude_sigs=eval_sigs)
        self.assertEqual(len(val_probs), 60)
        pools = partition_problems_by_skill(val_probs)
        for s in SKILL_STRATA:
            self.assertEqual(len(pools[s]), 12)
        val_sigs = {(tuple(sorted(p.numbers)), p.target) for p in val_probs}
        self.assertEqual(len(val_sigs & eval_sigs), 0)

        train_probs = build_balanced_dataset(400, seed=0, exclude_sigs=eval_sigs | val_sigs)
        train_sigs = {(tuple(sorted(p.numbers)), p.target) for p in train_probs}
        self.assertEqual(len(train_sigs & eval_sigs), 0)
        self.assertEqual(len(train_sigs & val_sigs), 0)

        # Sampling from skill pools works deterministically
        curr = GradientBucketCurriculum()
        batch = curr.sample_batch(partition_problems_by_skill(train_probs), 4, random.Random(7))
        self.assertEqual(len(batch), 4)

    def test_strict_fmt_overlong_reward(self) -> None:
        prob = CountdownProblem(numbers=[11, 14, 21], target=63, solution="(14 - 11) * 21")
        # 1) Unclosed truncation -> strictly 0.0 (zero-floor prevents early-surrender reward hacking)
        raw, shaped = compute_shaped_reward(
            "Let me try 11 + 14 + 21 = 46. No. Let me try...", prob, "strict_fmt_overlong", completion_tokens=512
        )
        self.assertEqual(raw, 0.0)
        self.assertEqual(shaped, 0.0)

        # 2) Concise correct answer (<=320 tok) -> +1.0
        raw, shaped = compute_shaped_reward(
            "<think>14 - 11 = 3, 3 * 21 = 63</think>\n<answer> (14 - 11) * 21 </answer>",
            prob,
            "strict_fmt_overlong",
            completion_tokens=120,
            max_new_tokens=512,
        )
        self.assertEqual(raw, 1.0)
        self.assertAlmostEqual(shaped, 1.0, places=6)

        # 3) Overlong correct answer (>320 tok) -> soft decay to 0.75 at 512 tok
        raw, shaped = compute_shaped_reward(
            "<think>Long search... 14 - 11 = 3, 3 * 21 = 63</think>\n<answer> (14 - 11) * 21 </answer>",
            prob,
            "strict_fmt_overlong",
            completion_tokens=512,
            max_new_tokens=512,
        )
        self.assertEqual(raw, 1.0)
        self.assertAlmostEqual(shaped, 0.75, places=6)

        # 4) Wrong closed answer -> strictly 0.0 (never beats truncated failure)
        raw, shaped = compute_shaped_reward(
            "Let me try adding them together carefully.\n<answer> 11 + 14 + 21 </answer>",
            prob,
            "strict_fmt_overlong",
            completion_tokens=100,
        )
        self.assertEqual(raw, 0.0)
        self.assertAlmostEqual(shaped, 0.0, places=6)

    def test_backward_sft_demo_format(self) -> None:
        prob = CountdownProblem(numbers=[11, 14, 21], target=63, solution="(14 - 11) * 21")
        demo = build_sft_demonstration(prob, backward_style=True)
        self.assertIn("<think>", demo)
        self.assertIn("</think>", demo)
        self.assertIn("Work backward from 63", demo)
        self.assertIn("<answer> (14 - 11) * 21 </answer>", demo)


@unittest.skipUnless(HAS_TORCH, "PyTorch required for SC++ loss tests")
class TestSmoothTailSCPP(unittest.TestCase):
    def test_low_entropy_fp16_tail_noise_has_no_dapo_cliff(self) -> None:
        """With tiny 1e-6 FP16 rounding noise in the tail, SC++ matches standard SC smoothness."""
        # Confident token: head covers 1 - 1e-5; p_tail=2e-6 vs q_tail=8e-6 (4x ratio outside DAPO [0.8, 1.28])
        q = torch.tensor([0.999992, 2e-6, 2e-6, 2e-6, 2e-6], dtype=torch.float64)
        p = torch.tensor([0.999998, 5e-7, 5e-7, 5e-7, 5e-7], dtype=torch.float64)
        # Head = top-2 tokens; tail has sum_p = 1.5e-6, sum_q = 6e-6 -> raw ratio = 0.25 < 0.8 (DAPO drops in SC+!)
        k = 2
        topk_ids = torch.tensor([[[0, 1]]], dtype=torch.long)
        samp_logp = q[:k].log().to(torch.float32).view(1, 1, k)
        dapo = METHODS["grpo_dapo_sc_pp"].correction
        assert dapo is not None

        def grad_for_variant(variant: str) -> torch.Tensor:
            logits = p.log().to(torch.float32).view(1, 1, -1).clone().requires_grad_(True)
            train_logp = torch.log_softmax(logits, dim=-1)
            loss = score_centering_loss(
                train_logp=train_logp,
                samp_logp=samp_logp,
                topk_ids=topk_ids,
                sampled_token=torch.tensor([[0]], dtype=torch.long),
                samp_token_logp=q[0].log().to(torch.float32).view(1, 1),
                advantage=torch.tensor([-1.0], dtype=torch.float32),
                use_sc=True,
                correction=dapo,
                sc_variant=variant,
            )
            loss.backward()
            assert logits.grad is not None
            return logits.grad.detach().clone().view(-1)

        g_std = grad_for_variant("standard")
        g_pp = grad_for_variant("plus_smooth")
        # Both must be nearly identical (no discontinuous alpha=1 -> 0 jump on 1e-6 tail noise)
        self.assertLess((g_std - g_pp).abs().max().item(), 1e-4)

    def test_high_tail_outlier_box_cap_reduces_bias(self) -> None:
        """When tail has substantial mass (>1e-3) and an outlier token, SC++ reduces gradient bias vs standard SC."""
        # V=10, k=3: head in q is [0,1,2] with q=[0.30, 0.25, 0.10] (q_k=0.10, q_tail=0.35)
        # Policy p matches head sum (p_tail=0.35 -> standard SC sees rho=1.0 and keeps entire tail),
        # but concentrates p[3]=0.25 on tail token 3 where q[3]=0.06 <= q_k=0.10 (true r[3]=4.17 > 1.28, dropped by DAPO!).
        # SC++ caps q_hat[3] <= q_k=0.10, sees p[3]/q_k=2.5 > 1.28, and correctly drops token 3 while keeping remaining tail!
        q = torch.tensor([0.30, 0.25, 0.10, 0.06, 0.06, 0.06, 0.05, 0.05, 0.04, 0.03], dtype=torch.float64)
        p = torch.tensor([0.30, 0.25, 0.10, 0.25, 0.02, 0.02, 0.02, 0.02, 0.01, 0.01], dtype=torch.float64)
        k = 3
        topk_ids = torch.tensor([[[0, 1, 2]]], dtype=torch.long)
        samp_logp = q[:k].log().to(torch.float32).view(1, 1, k)
        dapo = ISCorrection(level="token", low=0.8, high=1.28, outside="drop", sign="ppo").check()

        def expected_grad(variant: str) -> torch.Tensor:
            exp_g = torch.zeros(len(q), dtype=torch.float64)
            for y in range(len(q)):
                logits = p.log().to(torch.float32).view(1, 1, -1).clone().requires_grad_(True)
                train_logp = torch.log_softmax(logits, dim=-1)
                loss = score_centering_loss(
                    train_logp=train_logp,
                    samp_logp=samp_logp,
                    topk_ids=topk_ids,
                    sampled_token=torch.tensor([[y]], dtype=torch.long),
                    samp_token_logp=q[y].log().to(torch.float32).view(1, 1),
                    advantage=torch.tensor([1.0], dtype=torch.float32),
                    use_sc=True,
                    correction=dapo,
                    sc_variant=variant,
                )
                loss.backward()
                assert logits.grad is not None
                exp_g += q[y].item() * logits.grad.detach().double().view(-1)
            return exp_g

        # Exact expected gradient under true q must be 0 when correction=full? Actually bias vs exact DAPO-SC:
        # Compute exact full-vocab DAPO-SC expected gradient (k=V)
        full_ids = torch.arange(len(q), dtype=torch.long).view(1, 1, -1)
        full_samp = q.log().to(torch.float32).view(1, 1, -1)
        exact_g = torch.zeros(len(q), dtype=torch.float64)
        for y in range(len(q)):
            logits = p.log().to(torch.float32).view(1, 1, -1).clone().requires_grad_(True)
            train_logp = torch.log_softmax(logits, dim=-1)
            loss = score_centering_loss(
                train_logp=train_logp,
                samp_logp=full_samp,
                topk_ids=full_ids,
                sampled_token=torch.tensor([[y]], dtype=torch.long),
                samp_token_logp=q[y].log().to(torch.float32).view(1, 1),
                advantage=torch.tensor([1.0], dtype=torch.float32),
                use_sc=True,
                correction=dapo,
                sc_variant="standard",
            )
            loss.backward()
            assert logits.grad is not None
            exact_g += q[y].item() * logits.grad.detach().double().view(-1)

        bias_std = (expected_grad("standard") - exact_g).norm().item()
        bias_pp = (expected_grad("plus_smooth") - exact_g).norm().item()
        self.assertLess(bias_pp, bias_std)


if __name__ == "__main__":
    unittest.main()
