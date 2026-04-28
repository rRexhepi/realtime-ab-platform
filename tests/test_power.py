import math

import pytest

from src.stats.power import achieved_power, required_sample_size


def test_bernoulli_sample_size_matches_textbook():
    # Detecting a 1pp absolute lift on a 10% baseline at alpha=0.05,
    # power=0.8: closed-form n_per_arm = (1.96 + 0.8416)^2 * (.09 + .0979) / .0001
    # ≈ 14,749. (Kohavi's "16k" round number assumes slightly different inputs.)
    res = required_sample_size(
        family="bernoulli", baseline=0.10, mde_absolute=0.01, alpha=0.05, power=0.8
    )
    assert 14_500 <= res.n_per_arm <= 15_000
    assert res.n_total == 2 * res.n_per_arm


def test_relative_and_absolute_mde_agree():
    abs_res = required_sample_size(
        family="bernoulli", baseline=0.12, mde_absolute=0.012
    )
    rel_res = required_sample_size(
        family="bernoulli", baseline=0.12, mde_relative=0.10
    )
    assert abs_res.n_per_arm == rel_res.n_per_arm


def test_smaller_mde_needs_more_samples():
    big = required_sample_size(family="bernoulli", baseline=0.20, mde_absolute=0.05)
    small = required_sample_size(family="bernoulli", baseline=0.20, mde_absolute=0.01)
    assert small.n_per_arm > big.n_per_arm


def test_cuped_shrinks_required_n_proportionally():
    no_cuped = required_sample_size(
        family="gaussian", sigma2=1.0, mde_absolute=0.1, cuped_reduction=0.0
    )
    with_cuped = required_sample_size(
        family="gaussian", sigma2=1.0, mde_absolute=0.1, cuped_reduction=0.36
    )
    # 36% variance reduction → 36% fewer samples.
    ratio = with_cuped.n_per_arm / no_cuped.n_per_arm
    assert math.isclose(ratio, 0.64, abs_tol=0.01)


def test_higher_power_costs_more_samples():
    p80 = required_sample_size(family="bernoulli", baseline=0.1, mde_absolute=0.01, power=0.80)
    p95 = required_sample_size(family="bernoulli", baseline=0.1, mde_absolute=0.01, power=0.95)
    assert p95.n_per_arm > p80.n_per_arm


def test_achieved_power_recovers_design_power():
    # Round-trip: size for power=0.8, then evaluate power at that n. Must be ~0.8.
    res = required_sample_size(family="bernoulli", baseline=0.12, mde_absolute=0.012)
    p = achieved_power(
        family="bernoulli",
        n_per_arm=res.n_per_arm,
        baseline=0.12,
        mde_absolute=0.012,
        alpha=0.05,
    )
    assert abs(p - 0.8) < 0.02


def test_invalid_args_raise():
    with pytest.raises(ValueError):
        required_sample_size(family="bernoulli", baseline=0.1)  # missing MDE
    with pytest.raises(ValueError):
        required_sample_size(
            family="bernoulli", baseline=0.1, mde_absolute=0.01, mde_relative=0.1
        )
    with pytest.raises(ValueError):
        required_sample_size(family="bernoulli", baseline=1.5, mde_absolute=0.01)
    with pytest.raises(ValueError):
        required_sample_size(family="gaussian", mde_absolute=0.1)  # missing sigma2
    with pytest.raises(ValueError):
        required_sample_size(family="bernoulli", baseline=0.99, mde_absolute=0.05)  # p_t > 1
