"""seqecmpgroup returns an empty result when nothing is frequent (TX-INT-20261122-066).

With no frequent subsequence the row list was empty, so the result frame had no "p.value"
column and seqecmpgroup raised KeyError 'p.value'. The sibling functions (seqeapplysub,
seqerules, seqentrans) return empty frames there; seqecmpgroup now returns an empty result
with its usual columns.
"""

from __future__ import annotations

import traminex as tx


def _events():
    return tx.seqecreate(
        id=[1, 1, 2, 2, 3], timestamp=[0, 1, 0, 2, 1], event=["a", "b", "a", "c", "b"]
    )


def test_an_empty_mining_result_gives_an_empty_comparison():
    mined = tx.seqefsub(_events(), min_support=5)
    assert len(mined.subseq) == 0
    result = tx.seqecmpgroup(mined, group=["g", "h", "g"])
    assert len(result.data) == 0
    expected = [
        "Support",
        "p.value",
        "statistic",
        "index",
        "Freq.g",
        "Freq.h",
        "Resid.g",
        "Resid.h",
    ]
    assert list(result.data.columns) == expected


def test_a_non_empty_result_keeps_its_columns():
    mined = tx.seqefsub(_events(), min_support=1)
    result = tx.seqecmpgroup(mined, group=["g", "h", "g"])
    assert list(result.data.columns)[:4] == ["Support", "p.value", "statistic", "index"]
