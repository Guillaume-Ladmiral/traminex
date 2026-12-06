"""Relative event support and occurrence counts keep their frequency denominators."""

from fractions import Fraction

import numpy as np
import pandas as pd
import pytest

import traminex as tx


@pytest.mark.parametrize("selection", ["given", "proportion", "absolute"])
@pytest.mark.parametrize("weight", [1.0, 1e305, 1e308, np.nextafter(0.0, 1.0)])
def test_extreme_weights_keep_patterns_support_and_occurrences(selection, weight):
    events = tx.seqecreate(id=["p", "p", "q", "r"], timestamp=[1, 2, 1, 1], event=list("AAAB"))
    events.weights = [weight] * 3
    options = {
        "given": {"str_subseq": ["(A)", "(B)"]},
        "proportion": {"pmin_support": 0.25, "max_k": 1},
        "absolute": {"min_support": weight, "max_k": 1},
    }[selection]
    mined = tx.seqefsub(events, constraint=tx.seqeconstraint(count_method="CDIST_O"), **options)
    assert mined.as_character() == ["(A)", "(B)"]
    result = tx.seqentrans(mined, avg_occ=True).data
    np.testing.assert_allclose(result["Support"], [2 / 3, 1 / 3], rtol=1e-15, atol=0)
    np.testing.assert_allclose(result["Avg.occ"], [1, 1 / 3], rtol=1e-15, atol=0)
    np.testing.assert_array_equal(result["Count"], [3 * np.longdouble(weight), weight])
    sub = tx.seqentrans(mined[[1, 0]], avg_occ=True)
    np.testing.assert_allclose(sub.data["Avg.occ"], [1 / 3, 1], rtol=1e-15, atol=0)


def test_mixed_weights_keep_relative_threshold_and_raw_masses():
    events = tx.seqecreate(id=["p", "q", "r"], timestamp=[1] * 3, event=list("AAB"))
    tiny = float(np.nextafter(0.0, 1.0))
    events.weights = [1e308, 1e308, tiny]
    prop = tx.seqefsub(events, pmin_support=tiny, max_k=1)
    assert prop.as_character() == ["(A)"]
    mined = tx.seqefsub(events, min_support=tiny, max_k=1)
    assert mined.as_character() == ["(A)", "(B)"]
    raw = mined.data["Count"].to_numpy()
    assert raw[0] == 2 * np.longdouble(1e308)
    assert raw[1] == tiny
    expected = Fraction(tiny) / (2 * Fraction(1e308) + Fraction(tiny))
    assert float(mined.data["Support"].iloc[1]) == float(expected)
    assert tx.seqefsub(events, weighted=False, pmin_support=0.25, max_k=1).as_character() == [
        "(A)",
        "(B)",
    ]


def test_dataframe_average_accepts_a_wide_raw_count_and_total():
    unit = np.longdouble(1e308)
    frame = pd.DataFrame({"subseq": ["(A)"], "count": [2 * unit]}, dtype=object)
    frame.attrs["seqe_weight_total"] = 3 * unit
    result = tx.seqentrans(frame, avg_occ=True)
    np.testing.assert_allclose(result["avg_occ"], [2 / 3], rtol=1e-15, atol=0)


@pytest.mark.parametrize(
    "large,remainder,include_pair",
    [(1e308, 0.0, True), (1e308, 1.0, False), (1e20, 1.0, False), (1.0, 1e-20, False)],
)
def test_half_total_selection_resolves_a_difference_below_float_precision(
    large, remainder, include_pair
):
    events = tx.seqecreate(id=["p", "p", "q", "r"], timestamp=[1, 2, 1, 1], event=list("AABB"))
    events.weights = [large, large, remainder]
    result = tx.seqefsub(events, pmin_support=0.5, max_k=2)
    assert ("(A)-(A)" in result.as_character()) is include_pair
