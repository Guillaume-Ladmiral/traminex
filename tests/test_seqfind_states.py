"""seqfind compares states, not '-'-joined text (TX-INT-20261122-035).

R's seqfind pastes each sequence's states with "-" and compares the texts (seqfind.R:13-18),
so with the alphabet {a, b, a-b} the one-state sequence (a-b) matches the two-state
sequence (a, b): both read "a-b". That contradicts the method, which finds identical
sequences. traminex copied it; it now compares the states, void removed, missing kept.
Recorded as a correction of R. R's match and the control come from
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import warnings

import numpy as np
from r_goldens_integrated_audit import r_numbers, r_texts

import traminex as tx

_ALPHABET = ["a", "b", "a-b"]


def _objects():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        target = tx.seqdef([["a", "b"], ["a-b", "a-b"]], alphabet=_ALPHABET)
        joined = tx.seqdef([["a-b", None]], alphabet=_ALPHABET, right="DEL")
        twice = tx.seqdef([["a-b", "a-b"]], alphabet=_ALPHABET)
    return target, joined, twice


def test_r_matches_one_state_against_two_by_text():
    assert r_numbers("seqfind_joined_text", "match").tolist() == [1.0]
    assert r_texts("seqfind_joined_text", "target_text")[0] == "a-b"


def test_a_one_state_sequence_does_not_match_two_states():
    target, joined, _ = _objects()
    assert tx.seqfind(joined, target).tolist() == []


def test_identical_sequences_still_match():
    target, _, twice = _objects()
    expected = (r_numbers("seqfind_joined_text", "control") - 1).astype(int).tolist()
    assert tx.seqfind(twice, target).tolist() == expected == [1]


def test_missing_cells_take_part_and_void_does_not():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        target = tx.seqdef([["A", None, "B"], ["A", "B", None], ["A", "B", "B"]], right="DEL")
        reference = tx.seqdef([["A", None, "B"], ["A", "B", None]], right="DEL")
    assert np.asarray(tx.seqfind(reference, target)).tolist() == [0, 1]
