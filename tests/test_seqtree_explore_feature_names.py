"""Transition feature names are collision-free (TX-INT-20261122-009).

The exploratory tree named the transition from state a to state b ``tr_{a}_{b}``, so with
the states A, B_C, A_B and C the transitions A -> B_C and A_B -> C were both "tr_A_B_C";
prediction aligns columns by name, so reordering the alphabet changed 2 of 16 predictions
in the audit. An underscore or backslash inside a state is now escaped with a backslash
(``tr_A_B\\_C``), so names cannot collide, names of other states are unchanged, and a
permutation of the alphabet leaves the predictions unchanged.
"""

from __future__ import annotations

import numpy as np
import pytest

import traminex as tx

pytest.importorskip("sklearn")

_STATES = ["A", "B_C", "A_B", "C"]


def _data():
    rng = np.random.default_rng(7)
    rows = rng.choice(_STATES, size=(16, 6))
    labels = ["x" if ("A" in row[:3] and "C" in row[3:]) else "y" for row in rows.tolist()]
    return rows, labels


def test_transition_names_are_distinct():
    from traminex.seqtree_explore import _features_from_sequences

    rows, _ = _data()
    _, names = _features_from_sequences(tx.seqdef(rows, alphabet=_STATES), kind="transitions")
    assert len(names) == len(set(names)) == len(_STATES) ** 2
    assert "tr_A_B\\_C" in names and "tr_A\\_B_C" in names and "tr_A_A" in names


def test_reordering_the_alphabet_keeps_the_predictions():
    rows, labels = _data()
    fitted = tx.seqtree_fit(
        tx.seqdef(rows, alphabet=_STATES), labels, features="transitions", min_samples_leaf=1
    )
    original = tx.seqtree_predict(fitted, tx.seqdef(rows, alphabet=_STATES), features="transitions")
    reordered = tx.seqtree_predict(
        fitted, tx.seqdef(rows, alphabet=_STATES[::-1]), features="transitions"
    )
    assert reordered.tolist() == original.tolist()
