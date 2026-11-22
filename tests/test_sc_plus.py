"""Unit tests verifying PyTorch SC+ exact tail precision and box-constrained water-filling."""
import unittest

try:
    import torch
    import torch.nn.functional as F
    from src.losses import METHODS, resolve_correction, score_centering_loss
except ImportError:
    torch = None


@unittest.skipIf(torch is None, "PyTorch is required")
class ScoreCenteringPlusTests(unittest.TestCase):
    def _expected_grad_l2(self, p_list, q_list, method_key, topk=4, adv_val=1.0):
        spec = METHODS[method_key]
        corr = resolve_correction(method_key)
        p = torch.tensor(p_list, dtype=torch.float32)
        q = torch.tensor(q_list, dtype=torch.float32)
        z_base = p.log()
        q_top_vals, q_top_ids = torch.topk(q, k=topk, dim=-1)
        topk_ids = q_top_ids.view(1, 1, topk)
        samp_topk_logp = q_top_vals.log().view(1, 1, topk)
        adv = torch.tensor([[adv_val]], dtype=torch.float32)

        exp_grad = torch.zeros_like(p)
        for y in range(len(p_list)):
            z = z_base.clone().view(1, 1, len(p_list)).requires_grad_(True)
            train_logp = F.log_softmax(z, dim=-1)
            loss = score_centering_loss(
                train_logp=train_logp,
                samp_logp=samp_topk_logp,
                topk_ids=topk_ids,
                sampled_token=torch.tensor([[y]], dtype=torch.long),
                samp_token_logp=q[y].log().view(1, 1),
                advantage=adv,
                use_sc=spec.use_sc,
                correction=corr,
                sc_variant=spec.sc_variant,
            )
            loss.backward()
            exp_grad += q[y] * z.grad.view(-1).detach()
        return float(exp_grad.norm().item())

    def test_box_cap_reduces_high_p_tail_outlier_bias(self):
        p = [0.22, 0.18, 0.12, 0.10, 0.25, 0.030, 0.030, 0.030, 0.020, 0.020]
        q = [0.38, 0.26, 0.14, 0.06, 0.005, 0.035, 0.035, 0.035, 0.025, 0.025]
        for orig_k, plus_k in [("sc", "sc_plus"), ("tis_sc", "tis_sc_plus")]:
            b_orig = self._expected_grad_l2(p, q, orig_k)
            b_plus = self._expected_grad_l2(p, q, plus_k)
            self.assertLess(b_plus, b_orig * 0.60, f"{plus_k} should slash bias vs {orig_k}")

    def test_exact_tail_fixes_low_entropy_clamp_distortion(self):
        p = [0.60, 0.25, 0.10, 0.0492, 0.0003, 0.0002, 0.0001, 0.0001, 0.00005, 0.00005]
        q = [0.55, 0.28, 0.12, 0.0499, 0.00003, 0.00002, 0.00002, 0.00001, 0.00001, 0.00001]
        for orig_k, plus_k in [("sc", "sc_plus"), ("tis_sc", "tis_sc_plus"), ("grpo_dapo_sc", "grpo_dapo_sc_plus")]:
            b_orig = self._expected_grad_l2(p, q, orig_k)
            b_plus = self._expected_grad_l2(p, q, plus_k)
            self.assertLess(b_plus, b_orig * 0.10, f"{plus_k} should eliminate low-entropy clamp bias vs {orig_k}")

    def test_uniform_tail_remains_strictly_zero_bias(self):
        p = [0.20, 0.10, 0.15, 0.30, 0.075, 0.060, 0.050, 0.030, 0.020, 0.015]
        q = [0.40, 0.25, 0.15, 0.10, 0.030, 0.024, 0.020, 0.012, 0.008, 0.006]
        for key in ("sc_plus", "tis_sc_plus", "ppo_sc_plus", "grpo_dapo_sc_plus"):
            self.assertAlmostEqual(self._expected_grad_l2(p, q, key), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
