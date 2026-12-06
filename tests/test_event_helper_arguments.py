"""Event helper arguments (reviewer item G8-07).

- ``frequent_event_pairs_timegap(events, max_gap)`` returned an empty list for a NaN or
  negative ``max_gap``, indistinguishable from "no pairs"; such a gap is now refused.
- Assigning a 2 x 2 array as event sequence weights or lengths raised a TypeError from
  ``float()``; the values are read as one vector, as R's ``seqeweight<-`` reads a matrix by its
  length, so the size refusal names the problem. Weights that are NaN, negative or infinite
  stay accepted, as R accepts them.
"""

from __future__ import annotations

import numpy as np
import pytest

import traminex as tx
from traminex.events import EventSequence, frequent_event_pairs_timegap


@pytest.mark.parametrize("gap", [np.nan, -1])
def test_an_unusable_gap_is_refused(gap):
    events = EventSequence(id=["p", "p"], time=[0.0, 1.0], label=["a", "b"])
    with pytest.raises(ValueError, match="max_gap must be a non-negative number"):
        frequent_event_pairs_timegap(events, gap)


def test_a_zero_gap_is_still_valid():
    events = EventSequence(id=["p", "p"], time=[0.0, 0.0], label=["a", "b"])
    assert frequent_event_pairs_timegap(events, 0) == [(("a", "b"), 1, 1.0)]


@pytest.mark.parametrize(
    "attribute,message", [("weights", "eseq and weights"), ("lengths", "eseq and len")]
)
def test_a_matrix_is_read_by_its_length(attribute, message):
    eseq = tx.seqecreate(id=[1, 1, 2], timestamp=[0, 1, 0], event=["a", "b", "a"])
    with pytest.raises(ValueError, match=message):
        setattr(eseq, attribute, np.ones((2, 2)))
    setattr(eseq, attribute, np.array([[2.0], [3.0]]))
    assert getattr(eseq, attribute).tolist() == [2.0, 3.0]
