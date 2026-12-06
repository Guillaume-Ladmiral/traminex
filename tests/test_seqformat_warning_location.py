"""seqformat's warnings point at the caller's line (reviewer item G2-08).

The UserWarnings of the format conversions used fixed stack levels (2 or 3), which named a
line inside traminex/seqformat.py whenever the warning was raised a level deeper than
assumed (through ``seqformat`` and its normalizers), so a filter on the caller's module did
not match and the report pointed into the package. They now use the first frame outside
traminex, as the deprecation warnings do.
"""

from __future__ import annotations

import warnings

import pandas as pd
import pytest

import traminex as tx

_SPELLS = pd.DataFrame({"id": [1, 1], "b": [1, 8], "e": [2, 9], "s": ["A", "B"]})
_WIDE = pd.DataFrame({"id": [1, 2], "t1": ["A", "B"], "t2": ["B", "B"]})


def _record(call):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        call()
    return [entry for entry in caught if issubclass(entry.category, UserWarning)]


@pytest.mark.parametrize(
    "label,call",
    [
        (
            "missing set from the object",
            lambda: tx.seqformat(tx.seqdef([["A", "B"]]), from_="STS", to="STS"),
        ),
        (
            "pvar ignored",
            lambda: tx.seqformat(_SPELLS, from_="SPELL", to="STS", limit=5, pvar=[1, 2]),
        ),
        (
            "truncated at limit",
            lambda: tx.seqformat(_SPELLS, from_="SPELL", to="STS", limit=5),
        ),
        (
            "TSE ids replaced",
            lambda: tx.seqformat(
                _WIDE,
                from_="STS",
                to="TSE",
                var=[2, 3],
                tevent=tx.seqetm(tx.seqdef(_WIDE[["t1", "t2"]]), method="transition"),
                id=None,
            ),
        ),
    ],
)
def test_the_warning_names_this_file(label, call):
    caught = _record(call)
    assert caught, label
    assert {entry.filename for entry in caught} == {__file__}, label
