"""events_to_state_sequences reads the state at each grid time in any order (TX-INT-20261122-020).

The conversion walked the grid with a forward-only cursor, so a descending grid
[3, 2, 1, 0] gave Y at every time for events X@1, Y@3 (the ascending grid gives _, X, X, Y),
and a NaN grid time silently gave the fill. Each grid time now gets the state of the last
event at or before it, whatever the grid's order, and a missing grid time is refused.
Expected values: the definition (the state entered most recently at or before t).
"""

from __future__ import annotations

import numpy as np
import pytest

from traminex.events import EventSequence, events_to_state_sequences


def _events():
    return EventSequence(id=["p", "p"], time=[1.0, 3.0], label=["X", "Y"])


def _row(sts):
    return sts.to_strings()[0].split("-")


def test_a_descending_grid_reads_each_time_correctly():
    ascending = _row(events_to_state_sequences(_events(), time_grid=[0, 1, 2, 3]))
    descending = _row(events_to_state_sequences(_events(), time_grid=[3, 2, 1, 0]))
    assert ascending == ["_", "X", "X", "Y"]
    assert descending == ascending[::-1]


def test_an_arbitrary_order_reads_each_time_correctly():
    assert _row(events_to_state_sequences(_events(), time_grid=[2, 0, 3, 1.5])) == [
        "X",
        "_",
        "Y",
        "X",
    ]


def test_a_missing_grid_time_is_refused():
    with pytest.raises(ValueError, match="time_grid must not contain missing values"):
        events_to_state_sequences(_events(), time_grid=[0, np.nan, 2])
