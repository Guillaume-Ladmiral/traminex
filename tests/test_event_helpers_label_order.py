"""The event convenience helpers order labels as seqecreate does (reviewer item G8-06).

``frequent_events`` (ties), ``events_transition_matrix`` (rows and columns) and
``frequent_ngrams`` (ties) ordered labels by code point, B before a and b, while
``seqecreate``'s event dictionary uses R's collation (a, b, B). They now use R's collation
too.
"""

from __future__ import annotations

import traminex as tx
from traminex.events import EventSequence, events_transition_matrix, frequent_events


def _events():
    return EventSequence(
        id=["p", "p", "p", "q", "q", "q"],
        time=[0.0, 1.0, 2.0, 0.0, 1.0, 2.0],
        label=["B", "a", "b", "b", "B", "a"],
    )


def test_order_follows_the_event_dictionary():
    dictionary = list(
        tx.seqecreate(id=[1, 1, 1], timestamp=[0, 1, 2], event=["B", "a", "b"]).dictionary
    )
    assert dictionary == ["a", "b", "B"]
    assert [label for label, _, _ in frequent_events(_events())] == dictionary
    matrix = events_transition_matrix(_events())
    labels = list(matrix[0])  # (labels, counts)
    assert labels == dictionary
