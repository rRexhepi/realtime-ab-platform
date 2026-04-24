"""Sample Ratio Mismatch (SRM) detection.

If you planned a 50/50 split but observe 52/48 at n=10_000, something
is broken — assignment bug, redirect leak, bot filter — and the
experiment's results are untrustworthy. Fire an alarm early and loudly.

Chi-squared goodness-of-fit against the expected allocation. We alarm
at a conservative alpha (default 0.001) because SRM is a *bug signal*,
not a scientific inference — the cost of missing it (corrupted results)
dwarfs the cost of a false alarm (a quick sanity check).
"""

from __future__ import annotations

from collections.abc import Sequence

from scipy import stats


def srm_pvalue(observed: Sequence[int], expected_split: Sequence[float]) -> float:
    """Chi-squared goodness-of-fit p-value for the observed allocation."""
    observed = list(observed)
    expected_split = list(expected_split)
    if len(observed) != len(expected_split):
        raise ValueError("observed and expected_split must have the same length")
    if not observed or sum(observed) == 0:
        return 1.0
    total = sum(observed)
    s = sum(expected_split)
    if s <= 0.0:
        raise ValueError("expected_split must sum to a positive number")
    expected = [total * p / s for p in expected_split]
    _, p = stats.chisquare(f_obs=observed, f_exp=expected)
    return float(p)


def srm_alarm(
    observed: Sequence[int],
    expected_split: Sequence[float],
    alpha: float = 0.001,
) -> bool:
    """True if we should alarm — p-value below the (conservative) threshold."""
    return srm_pvalue(observed, expected_split) < alpha
