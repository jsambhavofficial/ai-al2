"""Split-conformal acceptance gate (Mohri & Hashimoto, ICML 2024 -- conformal factuality).

Problem it solves: the original pipeline accepted a claim as SUPPORTED when the verifier confidence passed a
hand-picked threshold (0.50), with no statement about how often a *false* claim slips through.

Here the threshold is calibrated on held-out claims. Let s be the verifier's P(SUPPORTS) for a claim. We collect s for
calibration claims whose gold label is REFUTES (known-false) and set the threshold tau to the ceil((n+1)(1-alpha))-th
smallest of those scores. A new claim is "certified supported" iff s > tau. If the new false claim is exchangeable with
the calibration false claims, then P(false claim is certified) <= alpha  (finite-sample, distribution-free).

What the guarantee does NOT cover: claims that are NOT_ENOUGH_INFO (their truth is unknown and they are excluded from
calibration), and data that differs in distribution from SciFact-style claims over the SciFact abstracts.
"""

import math
from typing import Dict, Sequence

import numpy as np


class ConformalGate:
    def __init__(self) -> None:
        self.false_scores = np.array([], dtype=float)

    def fit(self, scores_of_false_claims: Sequence[float]) -> "ConformalGate":
        self.false_scores = np.sort(np.asarray(scores_of_false_claims, dtype=float))
        return self

    @property
    def n_calibration(self) -> int:
        return int(len(self.false_scores))

    def threshold(self, alpha: float) -> float:
        """Smallest score cut-off that keeps P(accept | false claim) <= alpha. +inf means 'accept nothing'."""
        n = self.n_calibration
        if n == 0:
            return float("inf")
        k = math.ceil((n + 1) * (1.0 - alpha))
        if k > n:  # not enough calibration data for this alpha
            return float("inf")
        return float(self.false_scores[k - 1])

    def accept(self, score: float, alpha: float = 0.10) -> bool:
        return bool(score > self.threshold(alpha))

    def evaluate(self, scores: Sequence[float], is_false: Sequence[bool], alpha: float = 0.10) -> Dict[str, float]:
        """Empirical check on a held-out set: false-acceptance rate (should be <= alpha) and acceptance rate of true claims."""
        s = np.asarray(scores, dtype=float)
        f = np.asarray(is_false, dtype=bool)
        tau = self.threshold(alpha)
        acc = s > tau
        return {
            "alpha": alpha, "threshold": tau, "n_calibration_false_claims": self.n_calibration,
            "false_acceptance_rate": float(acc[f].mean()) if f.any() else float("nan"),
            "true_claim_acceptance_rate": float(acc[~f].mean()) if (~f).any() else float("nan"),
            "n_false": int(f.sum()), "n_other": int((~f).sum()),
        }
