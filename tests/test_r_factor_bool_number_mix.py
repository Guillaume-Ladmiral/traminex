"""A group that mixes booleans and numbers is refused in every order (TX-INT-20261122-017).

traminex refuses a grouping variable that mixes value kinds, as an R vector holds one
type ("group levels mix numbers and booleans"; tests/test_statistics_items.py). The
refusal missed ``[1, True]``, ``[True, 1]``, ``[0, False]``: Python merges ``True`` with
``1`` in a set, so ``r_factor_levels`` saw one kind, and ``r_factor`` then coded the
``True`` cases ``-1`` (missing), silently dropping them from group comparisons, trees,
cluster summaries and grouped plots. ``[True, 2]`` was refused all along; the same rule
now applies to every bool/number mix.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers, r_texts

import traminex as tx
from traminex._categorical_order import r_factor, r_factor_levels

MIXES = [
    pytest.param([1, 1, True, 1, 2, 2], id="one-and-true"),
    pytest.param([True, 1, 2], id="true-first"),
    pytest.param([0, False, 1], id="zero-and-false"),
    pytest.param([1.0, True], id="float-and-true"),
    pytest.param([np.int64(1), np.bool_(True)], id="numpy-scalars"),
    pytest.param([True, 2], id="control-already-refused"),
]


@pytest.mark.parametrize("values", MIXES)
def test_r_factor_levels_refuses_every_bool_number_mix(values):
    with pytest.raises(TypeError, match="group levels mix numbers and booleans"):
        r_factor_levels(np.array(values, dtype=object))


@pytest.mark.parametrize("values", MIXES)
def test_r_factor_refuses_every_bool_number_mix(values):
    with pytest.raises(TypeError, match="group levels mix numbers and booleans"):
        r_factor(np.array(values, dtype=object))


def test_a_grouped_function_refuses_the_mix_instead_of_dropping_cases():
    x = tx.seqdef([["A", "B", "A"], ["B", "B", "A"], ["A", "A", "B"], ["B", "A", "A"]])
    with pytest.raises(TypeError, match="group levels mix numbers and booleans"):
        tx.seqdiff(x, np.array([1, True, 1, 2], dtype=object))


@pytest.mark.parametrize(
    "case,values",
    [
        ("logical", [True, False, True]),
        ("numeric", [1, 2, 1.0]),
        ("logical_same", [np.bool_(True), True]),
    ],
)
def test_controls_one_kind_per_group_is_coded_as_r(case, values):
    # R's factor() levels and 1-based codes, from make_goldens_integrated_audit_fixes.R.
    got_labels, got_codes, _ = r_factor(np.array(values, dtype=object))
    assert got_labels == r_texts(f"factor_{case}", "levels")
    assert (got_codes + 1).tolist() == r_numbers(f"factor_{case}", "codes").astype(int).tolist()
