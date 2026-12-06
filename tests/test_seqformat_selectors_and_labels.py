"""seqformat column selectors, subset time labels and TSE column names.

- TX-INT-20261122-070: NumPy integers (``np.arange(1, 3)``, ``[np.int64(1), np.int64(2)]``,
  ``np.int64(2)``) were refused as ``var``, ``pvar``, ``covar``, ``id`` and ``begin``
  although Python ints and ranges work and R takes numeric selectors.
- TX-INT-20261122-071: an STS subset of an object starting at 10 was labelled T3, T4 and
  kept start 10, so its first column was timed as period 10; R names the columns T12 and
  T13 (live R, ``make_goldens_integrated_audit_fixes.R``).
- TX-INT-20261122-072 (a): ``STS_to_TSE(time_col="id")`` returned two columns named "id";
  it is refused, as ``toPersonPeriod`` refuses the same clash.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from r_goldens_integrated_audit import r_texts

import traminex as tx

_WIDE = pd.DataFrame({"a": ["A", "B"], "b": ["B", "B"], "c": ["C", "C"]})
_SPELLS = pd.DataFrame({"id": [1, 1], "b": [1, 3], "e": [2, 4], "s": ["A", "B"]})


@pytest.mark.parametrize(
    "var",
    [np.arange(1, 3), [np.int64(1), np.int64(2)], (np.int32(1), 2)],
    ids=["arange", "int64-list", "mixed-tuple"],
)
def test_numpy_integer_selectors_select_like_python_ints(var):
    expected = tx.seqformat(_WIDE, from_="STS", to="SPS", var=[1, 2])
    assert tx.seqformat(_WIDE, from_="STS", to="SPS", var=var) == expected


def test_a_numpy_integer_scalar_selects_one_column():
    assert tx.seqformat(_WIDE, from_="STS", to="SPS", var=np.int64(2)) == tx.seqformat(
        _WIDE, from_="STS", to="SPS", var=2
    )


@pytest.mark.parametrize("keyword", ["id", "begin"])
def test_numpy_integer_spell_columns_resolve_like_python_ints(keyword):
    default = {"id": 1, "begin": 2}[keyword]
    expected = tx.seqformat(_SPELLS, from_="SPELL", to="STS", limit=5, **{keyword: default})
    result = tx.seqformat(_SPELLS, from_="SPELL", to="STS", limit=5, **{keyword: np.int64(default)})
    assert result.to_strings() == expected.to_strings()


@pytest.mark.parametrize("var", [[True, False], [1.5], [0], np.array([[1, 2]])])
def test_other_selectors_keep_their_refusal(var):
    with pytest.raises(ValueError):
        tx.seqformat(_WIDE, from_="STS", to="SPS", var=var)


@pytest.mark.filterwarnings("ignore:\\s*'missing' set as:UserWarning")
@pytest.mark.parametrize("var,case", [([3, 4], "contiguous"), ([2, 4], "gapped")])
def test_a_subset_keeps_each_column_time(var, case):
    source = tx.seqdef([["A", "B", "C", "D"], ["B", "B", "C", "A"]], start=10)
    subset = tx.seqformat(source, from_="STS", to="STS", var=var)
    assert list(subset.xtlab) == r_texts(f"sts_subset_labels_{case}", "colnames")
    assert subset.start == 10 + var[0] - 1


@pytest.mark.filterwarnings("ignore:\\s*'missing' set as:UserWarning")
def test_a_subset_of_a_default_object_is_unchanged():
    source = tx.seqdef([["A", "B", "C", "D"]])
    subset = tx.seqformat(source, from_="STS", to="STS", var=[3, 4])
    assert (list(subset.xtlab), subset.start) == (["T3", "T4"], 3)


@pytest.mark.parametrize("time_col", ["id", "state"])
def test_sts_to_tse_refuses_a_clashing_time_column(time_col):
    with pytest.raises(ValueError, match="time_col must differ from 'id' and 'state'"):
        tx.STS_to_TSE(tx.seqdef([["A", "B"]]), time_col=time_col)


def test_sts_to_tse_keeps_distinct_names():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = tx.STS_to_TSE(tx.seqdef([["A", "B"]]), time_col="t")
    assert list(table.columns) == ["id", "t", "state"]
