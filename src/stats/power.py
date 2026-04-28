"""Power analysis: required sample size and achieved power.

Given a baseline rate, an MDE (minimum detectable effect), a
significance level alpha, and a target power (1 - beta), how many
users per arm? And given the n you have, what effect size can you
reliably detect?

Two metric families:

- ``bernoulli``: binary conversion. Variance is pinned by the baseline
  rate via p(1-p), so callers only supply baseline and lift.
- ``gaussian``: continuous outcome with caller-supplied per-arm
  variance (e.g. revenue per user).

Both formulas use the normal approximation for a two-sided two-sample
test of means with balanced allocation:

    n_per_arm = (z_{alpha/2} + z_beta)^2 * (sigma_c^2 + sigma_t^2) / delta^2

A CUPED variance reduction of r in [0, 1) shrinks the effective
variance by (1 - r), and the required sample size by the same factor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from scipy import stats

MetricFamily = Literal["bernoulli", "gaussian"]


@dataclass(frozen=True)
class PowerResult:
    n_per_arm: int
    n_total: int
    mde_absolute: float
    baseline: float | None
    alpha: float
    power: float
    cuped_reduction: float


def _z(p: float) -> float:
    return float(stats.norm.ppf(p))


def required_sample_size(
    *,
    family: MetricFamily,
    baseline: float | None = None,
    mde_absolute: float | None = None,
    mde_relative: float | None = None,
    sigma2: float | None = None,
    alpha: float = 0.05,
    power: float = 0.8,
    cuped_reduction: float = 0.0,
) -> PowerResult:
    """Per-arm sample size for a two-sided, balanced two-sample test.

    Exactly one of ``mde_absolute`` or ``mde_relative`` must be given.
    For ``family="bernoulli"`` the baseline rate is required and the
    treatment variance is taken at p_c + delta (the harder-to-detect
    side). For ``family="gaussian"`` the per-arm variance must be
    supplied via ``sigma2``.
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if not 0.0 < power < 1.0:
        raise ValueError("power must be in (0, 1)")
    if not 0.0 <= cuped_reduction < 1.0:
        raise ValueError("cuped_reduction must be in [0, 1)")
    if (mde_absolute is None) == (mde_relative is None):
        raise ValueError("specify exactly one of mde_absolute or mde_relative")

    if family == "bernoulli":
        if baseline is None or not 0.0 < baseline < 1.0:
            raise ValueError("bernoulli: baseline must be in (0, 1)")
        delta = mde_absolute if mde_absolute is not None else baseline * mde_relative
        if delta <= 0.0:
            raise ValueError("MDE must be positive")
        p_t = baseline + delta
        if not 0.0 < p_t < 1.0:
            raise ValueError("baseline + MDE must remain in (0, 1)")
        var_sum = baseline * (1 - baseline) + p_t * (1 - p_t)
    elif family == "gaussian":
        if sigma2 is None or sigma2 <= 0.0:
            raise ValueError("gaussian: sigma2 must be positive")
        if mde_relative is not None:
            if baseline is None:
                raise ValueError("gaussian + mde_relative requires baseline")
            delta = baseline * mde_relative
        else:
            delta = mde_absolute
        if delta <= 0.0:
            raise ValueError("MDE must be positive")
        var_sum = 2.0 * sigma2
    else:
        raise ValueError(f"unknown family: {family}")

    var_sum *= 1.0 - cuped_reduction
    z_alpha = _z(1.0 - alpha / 2.0)
    z_beta = _z(power)
    n = (z_alpha + z_beta) ** 2 * var_sum / (delta * delta)
    n_per_arm = int(math.ceil(n))
    return PowerResult(
        n_per_arm=n_per_arm,
        n_total=2 * n_per_arm,
        mde_absolute=float(delta),
        baseline=baseline,
        alpha=alpha,
        power=power,
        cuped_reduction=cuped_reduction,
    )


def achieved_power(
    *,
    family: MetricFamily,
    n_per_arm: int,
    baseline: float | None = None,
    mde_absolute: float | None = None,
    sigma2: float | None = None,
    alpha: float = 0.05,
    cuped_reduction: float = 0.0,
) -> float:
    """Achieved power for the given per-arm n and effect size.

    Useful for the inverse question: "we have 50k users, what's the
    smallest lift we can detect with 80% power?" Loop over candidate
    deltas until ``achieved_power`` crosses 0.8.
    """
    if n_per_arm <= 0:
        return 0.0
    if family == "bernoulli":
        if baseline is None or mde_absolute is None:
            raise ValueError("bernoulli: baseline and mde_absolute required")
        p_t = baseline + mde_absolute
        var_sum = baseline * (1 - baseline) + p_t * (1 - p_t)
        delta = mde_absolute
    elif family == "gaussian":
        if sigma2 is None or mde_absolute is None:
            raise ValueError("gaussian: sigma2 and mde_absolute required")
        var_sum = 2.0 * sigma2
        delta = mde_absolute
    else:
        raise ValueError(f"unknown family: {family}")

    var_sum *= 1.0 - cuped_reduction
    se = math.sqrt(var_sum / n_per_arm)
    z_alpha = _z(1.0 - alpha / 2.0)
    # Power = P(reject | H1) = Phi( |delta|/SE - z_alpha ) for one-sided slice
    # of a two-sided test (the wrong-tail piece is negligible at MDE > 0).
    return float(stats.norm.cdf(abs(delta) / se - z_alpha))
