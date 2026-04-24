"""CUPED — Controlled-experiment Using Pre-Experiment Data.

Adjusts a post-experiment metric Y by regressing out a pre-experiment
covariate X (typically the same metric measured in the pre-period):

    Y_adj = Y - theta * (X - mean(X))
    theta = Cov(Y, X) / Var(X)

Variance of Y_adj is (1 - rho^2) * Var(Y), where rho = corr(Y, X).
So if the covariate correlates 0.6 with the outcome, variance drops 36%
→ sample size needed for a given power drops by the same factor.

Reference: Deng, Xu, Kohavi, Walker (2013),
"Improving the Sensitivity of Online Controlled Experiments by
Utilizing Pre-Experiment Data."
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def cuped_theta(y: np.ndarray, x: np.ndarray) -> float:
    """OLS slope of Y on X. Returns 0.0 if X has no variance."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    var_x = x.var(ddof=1)
    if var_x <= 0.0:
        return 0.0
    cov_xy = np.cov(y, x, ddof=1)[0, 1]
    return float(cov_xy / var_x)


def cuped_adjust(y: np.ndarray, x: np.ndarray, theta: float | None = None) -> np.ndarray:
    """Return Y_adj = Y - theta * (X - mean(X)). theta fitted if not given."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if theta is None:
        theta = cuped_theta(y, x)
    return y - theta * (x - x.mean())


@dataclass
class CupedAdjuster:
    """Stateful CUPED adjuster.

    Fit θ on pooled pre-experiment data, then adjust any downstream Y
    using the same θ. Critical: θ must be learned on pre-period data
    *independent* of the experiment to avoid inflating false positives.
    """

    theta: float = 0.0
    mean_x: float = 0.0

    @classmethod
    def fit(cls, y_pre: np.ndarray, x_pre: np.ndarray) -> CupedAdjuster:
        theta = cuped_theta(y_pre, x_pre)
        return cls(theta=theta, mean_x=float(np.asarray(x_pre).mean()))

    def adjust(self, y: np.ndarray, x: np.ndarray) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return y - self.theta * (x - self.mean_x)

    def variance_reduction(self, y: np.ndarray, x: np.ndarray) -> float:
        """Empirical reduction factor 1 - Var(Y_adj)/Var(Y), in [0, 1)."""
        y = np.asarray(y, dtype=float)
        var_y = y.var(ddof=1)
        if var_y <= 0.0:
            return 0.0
        var_adj = self.adjust(y, x).var(ddof=1)
        return float(max(0.0, 1.0 - var_adj / var_y))
