import numpy as np

from src.stats.cuped import CupedAdjuster, cuped_adjust, cuped_theta


def test_theta_recovers_known_slope():
    rng = np.random.default_rng(0)
    x = rng.normal(size=10_000)
    y = 2.5 * x + rng.normal(scale=1.0, size=10_000)
    assert abs(cuped_theta(y, x) - 2.5) < 0.05


def test_theta_zero_when_x_constant():
    x = np.ones(100)
    y = np.arange(100, dtype=float)
    assert cuped_theta(y, x) == 0.0


def test_adjust_reduces_variance_when_correlated():
    rng = np.random.default_rng(1)
    x = rng.normal(size=20_000)
    y = 0.8 * x + rng.normal(scale=0.6, size=20_000)
    y_adj = cuped_adjust(y, x)
    assert y_adj.var(ddof=1) < 0.5 * y.var(ddof=1)


def test_adjust_preserves_mean():
    rng = np.random.default_rng(2)
    x = rng.normal(size=5_000)
    y = rng.normal(size=5_000) + 2.0 * x
    y_adj = cuped_adjust(y, x)
    # Mean is preserved because we center x.
    assert abs(y_adj.mean() - y.mean()) < 1e-10


def test_adjuster_fit_then_apply_reduces_variance():
    rng = np.random.default_rng(3)
    x_pre = rng.normal(size=10_000)
    y_pre = 0.9 * x_pre + rng.normal(scale=0.4, size=10_000)
    adjuster = CupedAdjuster.fit(y_pre, x_pre)

    x_exp = rng.normal(size=5_000)
    y_exp = 0.9 * x_exp + rng.normal(scale=0.4, size=5_000)
    reduction = adjuster.variance_reduction(y_exp, x_exp)
    assert reduction > 0.5
