"""Simplex Mirror-Descent (Exponentiated Gradient) adaptive bucket curriculum."""
from __future__ import annotations

import math
import random
from typing import Any

from src.countdown import CountdownProblem, SKILL_STRATA, classify_problem_skill


def project_bounded_simplex(
    weights: list[float],
    min_w: float | list[float] = 0.06,
    max_w: float | list[float] = 0.40,
) -> list[float]:
    """Project a non-negative vector onto {p: sum(p)=1, lo_i <= p_i <= hi_i}."""
    k = len(weights)
    if k == 0:
        return []
    lo_vec = [float(min_w)] * k if isinstance(min_w, (int, float)) else [float(x) for x in min_w]
    hi_vec = [float(max_w)] * k if isinstance(max_w, (int, float)) else [float(x) for x in max_w]
    if len(lo_vec) != k or len(hi_vec) != k:
        raise ValueError(f"Bounds length mismatch for K={k}")
    if any(lo > hi + 1e-12 for lo, hi in zip(lo_vec, hi_vec)):
        raise ValueError(f"Infeasible per-bucket bounds lo={lo_vec} hi={hi_vec}")
    if sum(lo_vec) > 1.0 + 1e-9 or sum(hi_vec) < 1.0 - 1e-9:
        raise ValueError(f"Infeasible simplex bounds sum(lo)={sum(lo_vec)}, sum(hi)={sum(hi_vec)}")
    total = sum(max(0.0, w) for w in weights)
    if total <= 0.0:
        p = [1.0 / k] * k
    else:
        p = [max(0.0, w) / total for w in weights]

    # Exact water-filling / active-set projection onto the box-constrained simplex.
    lo_val = min(x - hi for x, hi in zip(p, hi_vec)) - 1.0
    hi_val = max(x - lo for x, lo in zip(p, lo_vec)) + 1.0
    for _ in range(60):
        mid = 0.5 * (lo_val + hi_val)
        s = sum(min(hi, max(lo, x - mid)) for x, lo, hi in zip(p, lo_vec, hi_vec))
        if s > 1.0:
            lo_val = mid
        else:
            hi_val = mid
    tau = 0.5 * (lo_val + hi_val)
    out = [min(hi, max(lo, x - tau)) for x, lo, hi in zip(p, lo_vec, hi_vec)]
    norm = sum(out)
    return [x / norm for x in out]


class GradientBucketCurriculum:
    """Update per-skill sampling probabilities via KL-anchored mirror descent on val error.

    Every ``update_every`` steps, given per-bucket validation accuracies ``a_k``,
    computes prior-centered error ``e_k = (1 - a_k) - sum_j pi_j (1 - a_j)`` and updates
    relative log-odds ``delta_k`` around the target prior ``pi_k``:

        delta_k <- (1 - decay) * delta_k + eta * e_k
        q_k = softmax_k(log(pi_k) + delta_k)
        p_raw = (1 - eps) * q + eps * pi
        p = project_bounded_simplex(p_raw, lo_vec, hi_vec)

    When ``prior_weights=None``, ``pi_k = 1/K`` and this reduces identically to
    uniform-prior exponentiated gradient.
    """

    def __init__(
        self,
        strata: tuple[str, ...] = SKILL_STRATA,
        init_weights: dict[str, float] | None = None,
        eta: float = 1.5,
        decay: float = 0.15,
        eps: float = 0.30,
        min_w: float = 0.06,
        max_w: float = 0.40,
        prior_weights: dict[str, float] | None = None,
        min_weights: dict[str, float] | None = None,
        max_weights: dict[str, float] | None = None,
    ) -> None:
        self.strata = tuple(strata)
        self.eta = float(eta)
        self.decay = float(decay)
        self.eps = float(eps)
        self.min_w = float(min_w)
        self.max_w = float(max_w)

        k = len(self.strata)
        self.lo_vec: list[float] = [
            float(min_weights.get(s, self.min_w)) if min_weights is not None else self.min_w
            for s in self.strata
        ]
        self.hi_vec: list[float] = [
            float(max_weights.get(s, self.max_w)) if max_weights is not None else self.max_w
            for s in self.strata
        ]
        if prior_weights is not None:
            raw_pi = [max(1e-6, float(prior_weights.get(s, 1.0 / k))) for s in self.strata]
            pi_sum = sum(raw_pi)
            self.prior: list[float] = [x / pi_sum for x in raw_pi]
        else:
            self.prior = [1.0 / k] * k

        if init_weights is not None:
            raw_w = [max(1e-6, float(init_weights.get(s, pi))) for s, pi in zip(self.strata, self.prior)]
            w = project_bounded_simplex(raw_w, min_w=self.lo_vec, max_w=self.hi_vec)
        else:
            w = project_bounded_simplex(list(self.prior), min_w=self.lo_vec, max_w=self.hi_vec)
        log_ratio = [math.log(max(1e-9, wi) / max(1e-9, pi)) for wi, pi in zip(w, self.prior)]
        mean_lr = sum(log_ratio) / k
        self.logits: list[float] = [x - mean_lr for x in log_ratio]
        self.weights: list[float] = list(w)
        self.update_count: int = 0
        self.cursors: dict[str, int] = {s: 0 for s in self.strata}

    def weight_dict(self) -> dict[str, float]:
        return {s: float(w) for s, w in zip(self.strata, self.weights)}

    def update(self, bucket_accs: dict[str, float]) -> dict[str, float]:
        """Apply one prior-anchored mirror-descent step from per-bucket validation accuracies."""
        errs = [1.0 - max(0.0, min(1.0, float(bucket_accs.get(s, 0.5)))) for s in self.strata]
        mean_err = sum(pi * e for pi, e in zip(self.prior, errs))
        self.logits = [
            (1.0 - self.decay) * z + self.eta * (e - mean_err)
            for z, e in zip(self.logits, errs)
        ]
        tilted = [math.log(max(1e-9, pi)) + z for pi, z in zip(self.prior, self.logits)]
        max_t = max(tilted)
        exps = [math.exp(t - max_t) for t in tilted]
        sum_e = sum(exps)
        raw_p = [
            (1.0 - self.eps) * (e / sum_e) + self.eps * pi
            for e, pi in zip(exps, self.prior)
        ]
        self.weights = project_bounded_simplex(raw_p, min_w=self.lo_vec, max_w=self.hi_vec)
        self.update_count += 1
        return self.weight_dict()

    def sample_batch(
        self,
        pools: dict[str, list[CountdownProblem]],
        num_prompts: int,
        rng: random.Random,
    ) -> list[CountdownProblem]:
        """Draw ``num_prompts`` problems according to current bucket weights."""
        avail_strata = [s for s in self.strata if pools.get(s)]
        if not avail_strata:
            raise ValueError("Cannot sample from empty skill pools.")
        avail_weights = [self.weights[self.strata.index(s)] for s in avail_strata]
        chosen_strata = rng.choices(avail_strata, weights=avail_weights, k=num_prompts)
        batch: list[CountdownProblem] = []
        for s in chosen_strata:
            pool = pools[s]
            idx = self.cursors.get(s, 0) % len(pool)
            batch.append(pool[idx])
            self.cursors[s] = idx + 1
        return batch

    def state_dict(self) -> dict[str, Any]:
        return {
            "strata": list(self.strata),
            "logits": list(self.logits),
            "weights": list(self.weights),
            "update_count": int(self.update_count),
            "cursors": dict(self.cursors),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.logits = [float(x) for x in state["logits"]]
        self.weights = [float(x) for x in state["weights"]]
        self.update_count = int(state.get("update_count", 0))
        self.cursors = {str(k): int(v) for k, v in state.get("cursors", {}).items()}


class SmoothErrorCurriculum:
    """First-principles smooth curriculum driven by test distribution * smoothed error.

    Minimizes expected test error E = sum_k pi_k * (1 - a_k) with zero per-bucket hacks:
      1. Every K steps on the validation set, computes the target sampling distribution
         proportional to each bucket's Bayesian-smoothed test-error contribution:

             e_hat_k = ((1 - a_k) * N + alpha) / (N + 2 * alpha)
             p*_k    = Proj_{Delta_[min_w, max_w]}( pi_k * e_hat_k^beta / Z )

         where pi_k is the bucket's weight in the test distribution, N is the per-bucket
         validation count, alpha=1.0 is Laplace / Beta(1,1) smoothing, and [min_w, max_w]
         are universal simplex safety bounds shared identically by all buckets.
      2. Does NOT jump weights instantaneously on validation. Instead, on every training
         iteration t, takes one smooth gradient step on 0.5 * ||p - p*||_2^2:

             p^(t+1) = (1 - gamma) * p^(t) + gamma * p*
    """

    def __init__(
        self,
        strata: tuple[str, ...] = SKILL_STRATA,
        target_prior: dict[str, float] | None = None,
        val_n_per_bucket: int | dict[str, int] = 12,
        smoothing_alpha: float = 1.0,
        error_power: float = 1.0,
        prior_power: float = 1.0,
        acc_ema: float = 0.0,
        floor_eps: float = 0.30,
        step_gamma: float = 0.08,
        min_w: float = 0.05,
        max_w: float = 0.60,
    ) -> None:
        self.strata = tuple(strata)
        k = len(self.strata)
        if target_prior is not None:
            raw_pi = [max(1e-6, float(target_prior.get(s, 1.0 / k))) for s in self.strata]
            pi_sum = sum(raw_pi)
            self.prior: list[float] = [x / pi_sum for x in raw_pi]
        else:
            self.prior = [1.0 / k] * k
        if isinstance(val_n_per_bucket, dict):
            self.val_n_vec: list[int] = [max(1, int(val_n_per_bucket.get(s, 1))) for s in self.strata]
            self.val_n: int = max(1, int(round(sum(self.val_n_vec) / k)))
        else:
            self.val_n = max(1, int(val_n_per_bucket))
            self.val_n_vec = [self.val_n] * k
        self.alpha = max(0.0, float(smoothing_alpha))
        self.error_power = float(error_power)
        self.prior_power = float(prior_power)
        self.acc_ema = max(0.0, min(0.95, float(acc_ema)))
        self.floor_eps = max(0.0, min(1.0, float(floor_eps)))
        self.step_gamma = max(0.0, min(1.0, float(step_gamma)))
        self.min_w = float(min_w)
        self.max_w = float(max_w)

        init_p = project_bounded_simplex(list(self.prior), min_w=self.min_w, max_w=self.max_w)
        self.weights: list[float] = list(init_p)
        self.target_weights: list[float] = list(init_p)
        self.ema_accs: list[float] | None = None
        self.update_count: int = 0
        self.iter_steps: int = 0
        self.cursors: dict[str, int] = {s: 0 for s in self.strata}

    def weight_dict(self) -> dict[str, float]:
        return {s: float(w) for s, w in zip(self.strata, self.weights)}

    def target_dict(self) -> dict[str, float]:
        return {s: float(w) for s, w in zip(self.strata, self.target_weights)}

    def update(self, bucket_accs: dict[str, float]) -> dict[str, float]:
        """Recompute target distribution p* from validation accuracies without jumping p.

        Each bucket receives a built-in proportional floor `floor_eps * pi_k` (plus universal
        simplex floor `min_w`), while the remaining `(1 - floor_eps)` budget is allocated
        strictly by expected test-error contribution `pi_k^prior_power * e_hat_k^error_power`,
        where `e_hat_k` uses each bucket's true validation count `N_k` for Laplace smoothing.
        """
        cur_accs = [max(0.0, min(1.0, float(bucket_accs.get(s, 0.5)))) for s in self.strata]
        if self.acc_ema > 0.0 and self.ema_accs is not None:
            m = self.acc_ema
            used_accs = [m * prev + (1.0 - m) * cur for prev, cur in zip(self.ema_accs, cur_accs)]
        else:
            used_accs = cur_accs
        self.ema_accs = list(used_accs)

        raw: list[float] = []
        for pi_k, n_k, acc in zip(self.prior, self.val_n_vec, used_accs):
            denom = float(n_k) + 2.0 * self.alpha
            e_hat = ((1.0 - acc) * float(n_k) + self.alpha) / denom
            raw.append((max(1e-9, pi_k) ** self.prior_power) * (max(1e-9, e_hat) ** self.error_power))
        err_sum = sum(raw)
        err_dist = [x / err_sum for x in raw] if err_sum > 0.0 else list(self.prior)
        mixed = [
            self.floor_eps * pi_k + (1.0 - self.floor_eps) * q_k
            for pi_k, q_k in zip(self.prior, err_dist)
        ]
        self.target_weights = project_bounded_simplex(mixed, min_w=self.min_w, max_w=self.max_w)
        self.update_count += 1
        return self.weight_dict()

    def step_iter(self) -> dict[str, float]:
        """Advance live sampling weights one smooth gradient step toward target_weights."""
        if self.update_count > 0 and self.step_gamma > 0.0:
            g = self.step_gamma
            blended = [(1.0 - g) * cur + g * tgt for cur, tgt in zip(self.weights, self.target_weights)]
            norm = sum(blended)
            self.weights = [x / norm for x in blended]
            self.iter_steps += 1
        return self.weight_dict()

    def sample_batch(
        self,
        pools: dict[str, list[CountdownProblem]],
        num_prompts: int,
        rng: random.Random,
    ) -> list[CountdownProblem]:
        """Draw ``num_prompts`` problems according to current live bucket weights."""
        avail_strata = [s for s in self.strata if pools.get(s)]
        if not avail_strata:
            raise ValueError("Cannot sample from empty skill pools.")
        avail_weights = [self.weights[self.strata.index(s)] for s in avail_strata]
        chosen_strata = rng.choices(avail_strata, weights=avail_weights, k=num_prompts)
        batch: list[CountdownProblem] = []
        for s in chosen_strata:
            pool = pools[s]
            idx = self.cursors.get(s, 0) % len(pool)
            batch.append(pool[idx])
            self.cursors[s] = idx + 1
        return batch

    def state_dict(self) -> dict[str, Any]:
        return {
            "strata": list(self.strata),
            "weights": list(self.weights),
            "target_weights": list(self.target_weights),
            "ema_accs": list(self.ema_accs) if self.ema_accs is not None else None,
            "update_count": int(self.update_count),
            "iter_steps": int(self.iter_steps),
            "cursors": dict(self.cursors),
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.weights = [float(x) for x in state["weights"]]
        self.target_weights = [float(x) for x in state.get("target_weights", state["weights"])]
        ema = state.get("ema_accs")
        self.ema_accs = [float(x) for x in ema] if ema is not None else None
        self.update_count = int(state.get("update_count", 0))
        self.iter_steps = int(state.get("iter_steps", 0))
        self.cursors = {str(k): int(v) for k, v in state.get("cursors", {}).items()}


def partition_problems_by_skill(
    problems: list[CountdownProblem],
) -> dict[str, list[CountdownProblem]]:
    """Group a list of Countdown problems into the 5 canonical skill pools."""
    pools: dict[str, list[CountdownProblem]] = {s: [] for s in SKILL_STRATA}
    for prob in problems:
        skill = classify_problem_skill(prob)
        pools.setdefault(skill, []).append(prob)
    return pools
