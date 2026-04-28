"""Sample Ratio Mismatch (SRM) detection.

If a 50/50 design produces 52/48 at n=10_000, the allocation is broken
(assignment bug, redirect leak, bot filter) and downstream inference is
untrustworthy. Chi-squared goodness-of-fit against the expected split
catches it. The alarm threshold is conservative (default alpha=0.001)
because the cost of missing a real bug is much worse than the cost of
a false alarm.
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
    """True if we should alarm. P-value below the (conservative) threshold."""
    return srm_pvalue(observed, expected_split) < alpha
