"""A spell that overlaps the tmin window contributes its overlap (TX-INT-20261122-027).

SPELL to STS with ``process=False`` and ``tmin=3``: a spell from 2 to 5 was clipped to
positions 3-5, but one from 1 to 5 was dropped, because its start fell two periods before
the window. R stops on the first ("number of items to replace is not a multiple of
replacement length") and drops the second; ``make_goldens_integrated_audit_fixes.R``
records both. Both contradict what a window means, so traminex corrects R (a recorded
divergence): every spell that overlaps the window is clipped to it, as R itself does for
the spell that starts inside (the reference row below).
"""

from __future__ import annotations

import pandas as pd
import pytest
from r_goldens_integrated_audit import r_value


def _sts(begin, end=5, tmin=3):
    from traminex import seqformat

    spell = pd.DataFrame({"id": [1], "begin": [begin], "end": [end], "status": ["A"]})
    return seqformat(spell, from_="SPELL", to="STS", process=False, tmin=tmin, tmax=8)


def _r_row(case: str) -> str:
    outcome = r_value(case, "outcome")
    assert outcome.startswith("sequence:")
    # R's trailing NA cells are traminex's structural void.
    return "-".join("%" if cell == "NA" else cell for cell in outcome[9:].split(" ; "))


@pytest.mark.parametrize("begin", [1, 2])
def test_a_spell_starting_before_the_window_is_clipped_to_it(begin):
    assert _sts(begin).to_strings() == [_r_row("spell_window_begin3")]


def test_a_spell_starting_well_before_the_window_keeps_its_overlap():
    # Window 5..8, spell 1..6: positions 5 and 6 hold A, 7 and 8 nothing (definition).
    assert _sts(1, end=6, tmin=5).to_strings() == ["A-A-%-%"]


def test_control_a_spell_starting_inside_the_window_matches_r():
    assert _sts(3).to_strings() == [_r_row("spell_window_begin3")]


def test_control_a_spell_wholly_before_the_window_contributes_nothing():
    assert _sts(1, end=2).to_strings() == [_r_row("spell_window_begin1")]


def test_r_errs_or_drops_the_spells_traminex_clips():
    assert r_value("spell_window_begin2", "outcome").startswith("error: number of items")
    assert set(r_value("spell_window_begin1", "outcome")[9:].split(" ; ")) == {"NA"}


@pytest.mark.parametrize("first_end", [1, 2])
def test_a_filled_gap_reaching_into_the_window_is_clipped_to_it(first_end):
    # The gap between a spell before the window and one inside it is filled on the window's
    # side; R does so when the first spell ends one period before (the reference row) and
    # errs when it ends two periods before.
    from traminex import seqformat

    spell = pd.DataFrame(
        {"id": [1, 1], "begin": [1, 5], "end": [first_end, 6], "status": ["A", "B"]}
    )
    result = seqformat(
        spell, from_="SPELL", to="STS", process=False, tmin=3, tmax=8, fillblanks="Z"
    )
    assert result.to_strings() == [_r_row("spell_window_fillblanks_end2")]
    assert r_value("spell_window_fillblanks_end1", "outcome").startswith("error:")
