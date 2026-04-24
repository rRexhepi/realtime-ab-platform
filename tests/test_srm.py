from src.stats.srm import srm_alarm, srm_pvalue


def test_balanced_split_no_alarm():
    # 5_000 / 5_000 exactly against 50/50 expected.
    assert srm_pvalue([5_000, 5_000], [0.5, 0.5]) > 0.5
    assert not srm_alarm([5_000, 5_000], [0.5, 0.5])


def test_small_skew_no_alarm():
    # 1% skew at small n — chi-square easily explains this by chance.
    assert not srm_alarm([2_050, 1_950], [0.5, 0.5], alpha=0.001)


def test_large_skew_triggers_alarm():
    # 53/47 at n=20k is a classic SRM bug signature.
    assert srm_alarm([10_600, 9_400], [0.5, 0.5], alpha=0.001)


def test_three_variants():
    # Expected 40/40/20 but observed 45/40/15 at n=10k — real skew.
    assert srm_alarm([4_500, 4_000, 1_500], [0.4, 0.4, 0.2], alpha=0.001)


def test_accepts_unnormalized_weights():
    # expected_split of [1, 1] should behave as [0.5, 0.5].
    assert not srm_alarm([5_000, 5_050], [1, 1], alpha=0.001)


def test_zero_total_returns_one():
    # No data = no evidence of skew.
    assert srm_pvalue([0, 0], [0.5, 0.5]) == 1.0


def test_length_mismatch_raises():
    import pytest

    with pytest.raises(ValueError):
        srm_pvalue([100, 100], [0.33, 0.33, 0.34])
