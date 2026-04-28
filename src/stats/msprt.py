"""mSPRT: mixture Sequential Probability Ratio Test.

Sequential test of H0: delta = mu_T - mu_C = 0 vs. H1: delta ~ N(0, tau^2)
under a Gaussian likelihood with (known or pooled) variance sigma^2.

The test is always valid: you can evaluate the log likelihood ratio at
every incoming event and stop the moment it crosses log(1/alpha), and
the type-I error rate stays bounded by alpha.

Inverting the test gives an always-valid confidence interval, the set
of effect sizes the test would not reject. msprt_confidence_interval
returns it, with the same coverage guarantee under continuous monitoring.

See Johari, Pekelis, Walsh (2015) for the test, Howard et al. (2021)
for the connection to confidence sequences.
"""

from __future__ import annotations

import math


def msprt_log_likelihood_ratio(
    delta_hat: float,
    n_c: int,
    n_t: int,
    sigma2: float,
    tau2: float,
) -> float:
    """Log of the mSPRT likelihood ratio at the current sample.

    Parameters
    ----------
    delta_hat : observed difference in means (treatment - control).
    n_c, n_t  : per-arm sample sizes.
    sigma2    : pooled outcome variance (e.g., Bernoulli p*(1-p) or sample var).
    tau2      : prior variance on the effect size. Larger tau = flatter prior
                = more willing to reject H0 on modest evidence.

    Returns
    -------
    log(LR_n). Reject H0 when this exceeds log(1/alpha).
    """
    if n_c <= 0 or n_t <= 0 or sigma2 <= 0.0 or tau2 <= 0.0:
        return 0.0
    # Effective sample size for a difference of means.
    n_eff = 1.0 / (1.0 / n_c + 1.0 / n_t)  # = n_c * n_t / (n_c + n_t)
    # Gaussian-prior mSPRT closed form.
    v = sigma2 / n_eff
    denom = v + tau2
    shrinkage = v / denom
    log_lr = 0.5 * math.log(shrinkage) + (delta_hat * delta_hat) * tau2 / (2.0 * v * denom)
    return log_lr


def msprt_reject(
    delta_hat: float,
    n_c: int,
    n_t: int,
    sigma2: float,
    tau2: float,
    alpha: float = 0.05,
) -> bool:
    """True if we should reject H0 = no effect at level alpha."""
    if alpha <= 0.0 or alpha >= 1.0:
        raise ValueError("alpha must be in (0, 1)")
    return msprt_log_likelihood_ratio(delta_hat, n_c, n_t, sigma2, tau2) > math.log(1.0 / alpha)


def msprt_p_value(
    delta_hat: float,
    n_c: int,
    n_t: int,
    sigma2: float,
    tau2: float,
) -> float:
    """Always-valid p-value: 1/LR, clipped to [0, 1].

    Unlike a classical p-value, early stopping at p<alpha preserves
    the alpha-level guarantee, so this can be polled continuously.
    """
    log_lr = msprt_log_likelihood_ratio(delta_hat, n_c, n_t, sigma2, tau2)
    return float(min(1.0, math.exp(-log_lr)))


def msprt_confidence_interval(
    delta_hat: float,
    n_c: int,
    n_t: int,
    sigma2: float,
    tau2: float,
    alpha: float = 0.05,
) -> tuple[float, float]:
    """Always-valid (1 - alpha) confidence interval for the true delta.

    Constructed by inverting the mSPRT: the CI is the set of effect
    sizes delta_0 for which the test of H0: delta = delta_0 would NOT
    reject at level alpha. For the Gaussian-prior mSPRT this has a
    closed form. Like the test, the CI is valid at every sample size
    simultaneously, so you can stop whenever the interval excludes zero
    without inflating coverage error.

    Returns (lower, upper). When data is insufficient to bound the
    parameter, returns (-inf, +inf).
    """
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha must be in (0, 1)")
    if n_c <= 0 or n_t <= 0 or sigma2 <= 0.0 or tau2 <= 0.0:
        return (float("-inf"), float("inf"))
    n_eff = 1.0 / (1.0 / n_c + 1.0 / n_t)
    v = sigma2 / n_eff
    # Half-width^2 from inverting log_LR(delta_hat - delta_0) <= log(1/alpha).
    radius2 = (
        2.0 * v * (v + tau2) / tau2
        * (math.log(1.0 / alpha) + 0.5 * math.log((v + tau2) / v))
    )
    if radius2 <= 0.0:
        # Test would never reject at this alpha for any delta, so the interval is unbounded.
        return (float("-inf"), float("inf"))
    half_width = math.sqrt(radius2)
    return (delta_hat - half_width, delta_hat + half_width)
