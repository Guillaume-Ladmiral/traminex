"""seqMD accepts the void marker's text as ch_sep, as R does (TX-INT-20261122-069).

R refuses a ``ch.sep`` found in ``alphabet(channel, with.missing = TRUE)``, the states and
the missing marker (seqMD.R:57). traminex also checked the void marker, so ``ch_sep="%"``
was refused with "ch_sep symbol occurs in alphabet of at least one channel" although void is
no state. Expected values: R's combined alphabet and cells from
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_texts

import traminex as tx


def _channels():
    return [tx.seqdef([list("AAB"), list("BAB")]), tx.seqdef([list("xyy"), list("xxy")])]


def test_the_void_text_is_a_valid_separator():
    combined = tx.seqMD(_channels(), ch_sep="%")
    assert list(tx.alphabet(combined)) == r_texts("seqmd_void_separator", "alphabet")
    cells = [cell for row in combined.to_strings() for cell in row.split("-")]
    assert cells == r_texts("seqmd_void_separator", "cells")


def test_a_state_or_missing_text_is_still_refused():
    with pytest.raises(ValueError, match="ch_sep symbol occurs in alphabet"):
        tx.seqMD(_channels(), ch_sep="A")
    with pytest.raises(ValueError, match="ch_sep symbol occurs in alphabet"):
        tx.seqMD(_channels(), ch_sep="*")


@pytest.mark.parametrize("function", [tx.seqMD, tx.seqdistmc])
@pytest.mark.parametrize("what", ["MDseq", "cost", "diss"])
@pytest.mark.parametrize("reverse", [False, True])
def test_ambiguous_combined_symbols_preserve_tuple_identity(function, what, reverse):
    rows = [("A~", "B"), ("A", "~B"), ("A", "B")]
    if reverse:
        rows.reverse()
    channels = [tx.seqdef([[r[k]] for r in rows]) for k in (0, 1)]
    options = dict(what=what, method="HAM", sm="CONSTANT")
    hand = np.array([[2 * sum(a != b for a, b in zip(u, v)) for v in rows] for u in rows])
    unambiguous = function(channels, ch_sep="+", **options)
    labels = ["+".join(row) for row in rows]
    if what == "MDseq":
        assert unambiguous.to_strings() == labels
    elif what == "cost":
        order = [unambiguous["alphabet"].index(label) for label in labels]
        np.testing.assert_array_equal(unambiguous["sm"][np.ix_(order, order)], hand)
    else:
        np.testing.assert_array_equal(unambiguous, hand)
    with pytest.raises(ValueError, match="ambiguous") as error:
        function(channels, ch_sep="~~", **options)
    assert "('A~', 'B')" in str(error.value)
    assert "('A', '~B')" in str(error.value)


@pytest.mark.parametrize("function", [tx.seqMD, tx.seqdistmc])
def test_materialized_void_and_literal_separator(function):
    channels = [tx.seqdef([["A", None], ["B", "B"]]), tx.seqdef([["X", "X"], ["Y", "Y"]])]
    with pytest.warns(UserWarning, match="different length"):
        result = function(channels, what="MDseq", ch_sep="%")
    assert result.to_strings() == ["A%X-%%X", "B%Y-B%Y"]
    with pytest.warns(UserWarning, match="different length"):
        result = function(channels, what="MDseq", ch_sep="+")
    assert result.to_strings() == ["A+X-%+X", "B+Y-B+Y"]
    channels[0] = tx.seqdef([["%", "A"], ["B", "B"]], void="VOID")
    for sep in ("%", "*"):
        with pytest.raises(ValueError, match="ch_sep symbol occurs in alphabet"):
            function(channels, what="MDseq", ch_sep=sep)
