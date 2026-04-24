import math

import numpy as np

from src.stats.msprt import msprt_log_likelihood_ratio, msprt_p_value, msprt_reject


def test_zero_delta_does_not_reject():
    log_lr = msprt_log_likelihood_ratio(delta_hat=0.0, n_c=1000, n_t=1000, sigma2=0.25, tau2=0.01)
    # At delta=0, closed form is 0.5 * log(shrinkage) which is negative.
    assert log_lr < 0.0
    assert not msprt_reject(0.0, 1000, 1000, 0.25, 0.01, alpha=0.05)


def test_large_delta_rejects_eventually():
    # delta = 0.05, per-arm n = 20k, Bernoulli-ish var.
    # Effect is large relative to noise → must reject.
    assert msprt_reject(delta_hat=0.05, n_c=20_000, n_t=20_000, sigma2=0.24, tau2=0.005, alpha=0.05)


def test_p_value_monotone_in_delta():
    p_small = msprt_p_value(0.001, 1_000, 1_000, 0.25, 0.01)
    p_large = msprt_p_value(0.05, 1_000, 1_000, 0.25, 0.01)
    assert p_large < p_small
    assert 0.0 <= p_small <= 1.0
    assert 0.0 <= p_large <= 1.0


def test_peeking_preserves_alpha_under_h0():
    """Type-I error rate under H0 (delta=0) from continuous peeking
    should be bounded by alpha. This is the whole point of mSPRT.

    Monte Carlo over 200 simulations of a 50/50 binary experiment with
    no real effect. False-positive rate must stay close to alpha=0.05
    even though we evaluate the test at every event.
    """
    rng = np.random.default_rng(42)
    alpha = 0.05
    tau2 = 0.005
    p_base = 0.12
    sigma2 = p_base * (1 - p_base)
    n_sims = 200
    n_per_arm = 2_000
    false_positives = 0
    for _ in range(n_sims):
        c = rng.binomial(1, p_base, size=n_per_arm)
        t = rng.binomial(1, p_base, size=n_per_arm)
        # Peek every 100 events.
        rejected = False
        for k in range(100, n_per_arm + 1, 100):
            delta_hat = t[:k].mean() - c[:k].mean()
            if msprt_reject(delta_hat, k, k, sigma2, tau2, alpha=alpha):
                rejected = True
                break
        if rejected:
            false_positives += 1
    observed_alpha = false_positives / n_sims
    # Allow some Monte Carlo slack — must stay at or below ~2x alpha.
    assert observed_alpha <= 2 * alpha, f"peeking inflated alpha to {observed_alpha}"


def test_invalid_alpha_raises():
    import pytest

    with pytest.raises(ValueError):
        msprt_reject(0.0, 10, 10, 0.1, 0.01, alpha=0.0)


def test_log_lr_zero_when_no_data():
    assert msprt_log_likelihood_ratio(0.05, 0, 0, 0.25, 0.01) == 0.0


def test_reject_threshold_at_log_one_over_alpha():
    # Construct a case just above threshold: log_lr must exceed log(1/alpha).
    for alpha in (0.05, 0.01, 0.001):
        # Find an (n, delta) combo where we can verify the boundary is respected.
        n = 10_000
        delta = 0.02
        log_lr = msprt_log_likelihood_ratio(delta, n, n, 0.24, 0.005)
        rejected = msprt_reject(delta, n, n, 0.24, 0.005, alpha=alpha)
        assert rejected == (log_lr > math.log(1.0 / alpha))
