"""seqdef input forms (TX-INT-20261122-062; reviewer items G1-07, G1-08).

- ``start`` was truncated with ``int()``: 2.5 became 2 silently. R keeps the value it is
  given (used only for labels); traminex keeps time positions whole, so 2.0 is 2 and 2.5
  is refused (a recorded divergence).
- A plain vector of strings was refused ("seqdef expects a 2D table of states"); R reads it
  as one column, exactly like a one-column matrix.
- SPS data given as a list of lists was refused with a message about one-dimensional input,
  though the same rows as a 2-D array or a data frame work.

R's values come from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers, r_texts

from traminex import seqconc, seqdef


@pytest.mark.parametrize(
    "start,expected", [(2, 2), (2.0, 2), (np.int64(3), 3), (np.float64(4.0), 4)]
)
def test_integral_start_values_are_accepted(start, expected):
    assert seqdef([["A", "B"]], start=start).start == expected


@pytest.mark.parametrize("start", [2.5, -0.5])
def test_a_non_integral_start_is_refused_not_truncated(start):
    assert r_numbers("seqdef_fractional_start", "start").tolist() == [2.5]  # R keeps it
    with pytest.raises(ValueError, match="start must be a whole number"):
        seqdef([["A", "B"]], start=start)


def test_a_plain_vector_of_compressed_strings_is_one_column():
    compressed = seqdef(["A-B-C", "A-A"])
    assert list(seqconc(compressed)) == r_texts("seqdef_character_vector_compressed", "seqconc")
    assert compressed.ids == r_texts("seqdef_character_vector_compressed", "rownames")


def test_a_plain_vector_reads_like_a_one_column_matrix():
    single = seqdef(["A", "B", "A"])
    assert list(single.data.shape) == r_numbers("seqdef_character_vector_single", "dim").tolist()
    cells = [cell for row in single.to_strings() for cell in row.split("-")]
    assert cells == r_texts("seqdef_character_vector_single", "cells")
    matrix = seqdef(np.array([["A"], ["B"], ["A"]], dtype=object))
    assert single.ids == matrix.ids
    assert single.to_strings() == matrix.to_strings()
    with_missing = seqdef(["A", None, "B"])
    assert with_missing.to_strings() == seqdef([["A"], [None], ["B"]]).to_strings()


def test_a_lone_string_is_still_refused():
    with pytest.raises(ValueError, match="2D table"):
        seqdef("A-B-C")


def test_sps_rows_as_a_list_of_lists_work_like_a_two_dimensional_array():
    rows = [["(A,2)-(B,1)"], ["(B,3)"]]
    expected = seqdef(np.array(rows, dtype=object), informat="SPS")
    result = seqdef(rows, informat="SPS")
    assert result.to_strings() == expected.to_strings() == ["A-A-B", "B-B-B"]
    assert result.ids == expected.ids
