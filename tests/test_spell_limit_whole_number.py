"""SPELL to STS: a whole-number limit, and gaps filled up to the window's end (reviewer item G2-13).

R documents ``limit`` as an integer but accepts 10.5: it builds 10 columns and compares its
gap test with 10.5, so ``limit = 10`` and ``limit = 10.5`` give different cells; traminex
truncated 10.5 with ``int()``. It is now refused, as other whole-number arguments are, and
an integral float such as 10.0 is accepted.

R's gap test (``sstart - 1 < limit``) also leaves a ``fillblanks`` gap that ends on the
window's last period empty: periods 3 to 10 are blank at ``limit = 10`` but filled at
``limit = 11``, so the same periods change with the width of the window. traminex fills the
part of the gap inside the window (a recorded correction of R). Expected values: R's
cells from ``make_goldens_integrated_audit_fixes.R``; the corrected window is R's wider
window cut to the narrower width.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from r_goldens_integrated_audit import r_texts

import traminex as tx

# R warns too when the spell past the window is cut ("sequences truncated at limit").
pytestmark = pytest.mark.filterwarnings(r"ignore:\d+ sequences truncated at limit:UserWarning")

_SPELLS = pd.DataFrame({"id": [1, 1], "begin": [1, 11], "end": [2, 11], "status": ["A", "B"]})


def _cells(limit, spells=_SPELLS):
    result = tx.seqformat(spells, from_="SPELL", to="STS", limit=limit, fillblanks="Z")
    blank = {result.nr_code, result.void_code}
    return [None if code in blank else result.alphabet[code] for code in result.data[0].tolist()]


def _r_cells(case):
    return r_texts(case, "cells")


def test_r_fills_the_gap_only_in_the_wider_window():
    assert _r_cells("spell_fillblanks_limit_10")[2:] == [None] * 8
    assert _r_cells("spell_fillblanks_limit_11")[2:10] == ["Z"] * 8


@pytest.mark.parametrize("limit", [10, 10.0, np.int64(10), np.float64(10.0)])
def test_a_gap_ending_on_the_last_period_is_filled(limit):
    assert _cells(limit) == _r_cells("spell_fillblanks_limit_11")[:10]


def test_the_wider_window_is_unchanged():
    assert _cells(11) == _r_cells("spell_fillblanks_limit_11")


def test_a_gap_reaching_past_the_window_is_filled_inside_it():
    spells = _SPELLS.assign(begin=[1, 13], end=[2, 13])
    r_wide = _r_cells("spell_fillblanks_far_limit_13")
    assert r_wide == ["A", "A"] + ["Z"] * 10 + ["B"]
    assert _cells(13, spells) == r_wide
    assert _cells(10, spells) == r_wide[:10]


@pytest.mark.parametrize("limit", [10.5, 9.999])
def test_a_fractional_limit_is_refused(limit):
    assert _r_cells("spell_fillblanks_limit_10.5")[2:] == ["Z"] * 8  # R's 10 columns
    with pytest.raises(ValueError, match="limit must be a whole number"):
        tx.seqformat(_SPELLS, from_="SPELL", to="STS", limit=limit, fillblanks="Z")


def test_a_non_number_limit_keeps_its_refusal():
    with pytest.raises(ValueError, match="'limit' must be a number"):
        tx.seqformat(_SPELLS, from_="SPELL", to="STS", limit="10")
