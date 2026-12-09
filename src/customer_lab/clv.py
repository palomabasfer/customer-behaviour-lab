"""Customer lifetime value: BG/NBD (purchases) and Gamma-Gamma (spend), written from the papers.

Fader, Hardie and Lee (2005), "Counting your customers the easy way"; Fader and Hardie (2013) for
the Gamma-Gamma spend model. Time is measured in weeks."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import gammaln, hyp2f1

A_MIN = 1.05  # the finite-horizon formula below needs a > 1


def _bgnbd_loglik(params, x, tx, T):
    r, alpha, a, b = np.exp(params)
    a1 = gammaln(r + x) - gammaln(r) + r * np.log(alpha)
    a2 = gammaln(a + b) + gammaln(b + x) - gammaln(b) - gammaln(a + b + x)
    a3 = -(r + x) * np.log(alpha + T)
    a4 = np.log(a) - np.log(np.maximum(b + x - 1, 1e-12)) - (r + x) * np.log(alpha + tx)
    return a1 + a2 + np.logaddexp(a3, np.where(x > 0, a4, -np.inf))


@dataclass
class BGNBD:
    r: float
    alpha: float
    a: float
    b: float

    @classmethod
    def fit(cls, x, tx, T) -> BGNBD:
        """x repeat purchases, tx weeks from first to last purchase, T weeks from first to cutoff."""
        x, tx, T = (np.asarray(v, float) for v in (x, tx, T))
        best = None
        for start in ([0.0, 2.0, 0.5, 0.0], [-1.0, 1.0, 1.0, 1.0]):
            res = minimize(
                lambda p: -_bgnbd_loglik(p, x, tx, T).sum(),
                start,
                method="L-BFGS-B",
                bounds=[(-5, 5), (-5, 5), (np.log(A_MIN), 5), (-5, 5)],
            )
            if best is None or res.fun < best.fun:
                best = res
        r, alpha, a, b = np.exp(best.x)
        return cls(float(r), float(alpha), float(a), float(b))

    def probability_alive(self, x, tx, T) -> np.ndarray:
        x, tx, T = (np.asarray(v, float) for v in (x, tx, T))
        ratio = (
            self.a
            / np.maximum(self.b + x - 1, 1e-12)
            * ((self.alpha + T) / (self.alpha + tx)) ** (self.r + x)
        )
        return np.where(x > 0, 1 / (1 + ratio), 1.0)

    def expected_purchases(self, t, x, tx, T) -> np.ndarray:
        """Expected number of purchases in the next t weeks (needs a > 1)."""
        x, tx, T = (np.asarray(v, float) for v in (x, tx, T))
        r, alpha, a, b = self.r, self.alpha, self.a, self.b
        z = t / (alpha + T + t)
        hyper = hyp2f1(r + x, b + x, a + b + x - 1, z)
        head = (a + b + x - 1) / (a - 1) * (1 - ((alpha + T) / (alpha + T + t)) ** (r + x) * hyper)
        tail = 1 + np.where(
            x > 0, a / np.maximum(b + x - 1, 1e-12) * ((alpha + T) / (alpha + tx)) ** (r + x), 0.0
        )
        return head / tail


@dataclass
class GammaGamma:
    p: float
    q: float
    gamma: float

    @staticmethod
    def _loglik(params, m, x):
        p, q, g = np.exp(params)
        return (
            gammaln(p * x + q)
            - gammaln(p * x)
            - gammaln(q)
            + q * np.log(g)
            + (p * x - 1) * np.log(m)
            + p * x * np.log(x)
            - (p * x + q) * np.log(g + m * x)
        )

    @classmethod
    def fit(cls, mean_value, n_purchases) -> GammaGamma:
        m, x = np.asarray(mean_value, float), np.asarray(n_purchases, float)
        keep = (x >= 2) & (m > 0)
        res = minimize(
            lambda p: -cls._loglik(p, m[keep], x[keep]).sum(),
            [0.5, 1.0, 1.0],
            method="L-BFGS-B",
            bounds=[(-5, 8), (-3, 8), (-5, 8)],
        )
        p, q, g = np.exp(res.x)
        return cls(float(p), float(max(q, 1.0001)), float(g))

    def expected_value(self, mean_value, n_purchases) -> np.ndarray:
        m, x = np.asarray(mean_value, float), np.asarray(n_purchases, float)
        return self.p * (self.gamma + m * x) / (self.p * x + self.q - 1)
