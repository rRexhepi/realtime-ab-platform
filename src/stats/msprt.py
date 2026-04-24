"""mSPRT — mixture Sequential Probability Ratio Test.

Sequential test of H0: delta = mu_T - mu_C = 0 vs. H1: delta ~ N(0, tau^2)
under a Gaussian likelihood with (known or pooled) variance sigma^2.

Key property: the test is *always valid* — you can evaluate the log
likelihood ratio at every incoming event and stop the moment it crosses
log(1/alpha), without inflating the type-I error rate. This is exactly
what Optimizely, Netflix, and LinkedIn use for continuous monitoring.

Reference: Johari, Pekelis, Walsh (2015),
"Always Valid Inference: Bringing Sequential Analysis to A/B Testing."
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

    This is the value you can plot in a dashboard and safely peek at
    continuously. Unlike a classical p-value, early stopping at p<alpha
    preserves the alpha-level guarantee.
    """
    log_lr = msprt_log_likelihood_ratio(delta_hat, n_c, n_t, sigma2, tau2)
    return float(min(1.0, math.exp(-log_lr)))
