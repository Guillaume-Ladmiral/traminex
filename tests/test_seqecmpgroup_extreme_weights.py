"""Weighted event comparisons retain absolute Yates corrections at exponent boundaries."""

import numpy as np
import pytest

import traminex as tx


def _event_patterns(events, weights):
    data = tx.seqecreate(id=list(range(len(events))), timestamp=[1] * len(events), event=events)
    data.weights = weights
    return tx.seqefsub(data, str_subseq=["(A)"], weighted=False)


@pytest.mark.parametrize("mass", [np.nextafter(0.0, 1.0), 1e-160, 1e200, 1e308])
def test_balanced_groups_have_zero_statistic_and_half_frequency(mass):
    patterns = _event_patterns(["A", "A", "B", "B"], [mass] * 4)
    row = tx.seqecmpgroup(patterns, ["a", "b", "a", "b"]).data.iloc[0]
    np.testing.assert_array_equal(
        row[["statistic", "p.value", "Freq.a", "Freq.b"]], [0, 1, 0.5, 0.5]
    )
    np.testing.assert_array_equal(row[["Resid.a", "Resid.b"]], [0, 0])


@pytest.mark.parametrize("mass", [np.nextafter(0.0, 1.0), 1e-160, 1e200, 1e308])
def test_segregated_groups_preserve_yates_and_absolute_residuals(mass):
    patterns = _event_patterns(["A", "A", "B", "B"], [mass] * 4)
    row = tx.seqecmpgroup(patterns, ["a", "a", "b", "b"]).data.iloc[0]
    # Every expected count equals mass. All four absolute deviations are mass.
    correction = min(0.5, mass)
    expected = float(4 * (np.longdouble(mass) - correction) ** 2 / mass)
    assert row["statistic"] == expected
    assert row["p.value"] == (1 if expected == 0 else 0)
    np.testing.assert_array_equal(row[["Freq.a", "Freq.b"]], [1, 0])
    np.testing.assert_allclose(
        row[["Resid.a", "Resid.b"]], [np.sqrt(mass), -np.sqrt(mass)], rtol=2e-15, atol=0
    )


def test_small_finite_increments_remain_visible_beside_large_balanced_counts():
    patterns = _event_patterns(["A", "A", "B", "A", "B", "B"], [1e308, 4, 1e308, 1e308, 1e308, 4])
    row = tx.seqecmpgroup(patterns, ["a", "a", "a", "b", "b", "b"]).data.iloc[0]
    # Observed cells are H,H+4,H+4,H; every expected count is H+2.
    np.testing.assert_allclose(row[["Resid.a", "Resid.b"]], [2e-154, -2e-154], rtol=2e-15, atol=0)
    np.testing.assert_allclose(row["statistic"], 9e-308, rtol=2e-15, atol=0)


def test_positive_extreme_mass_does_not_hide_a_genuine_zero_group_margin():
    patterns = _event_patterns(["A", "B", "A"], [1e308, 1e308, 0])
    with pytest.raises(ValueError, match="zero total weight"):
        tx.seqecmpgroup(patterns, ["a", "a", "b"])
