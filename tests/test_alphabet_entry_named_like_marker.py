"""An alphabet entry spelled like the nr marker names the marker (TX-INT-20261122-055).

R identifies such an entry with the missing marker: ``seqdef(alphabet = c("A","B","*"))``
lists "*" in ``alphabet()`` yet ``seqstatf`` (``with.missing = FALSE``) counts the missing
cell under it, against its own documented exclusion of missing values. traminex reads the
entry as the marker, on the STS route of ``seqdef`` (the seqdef ledger row) and for a
hand-built ``STSList`` whose external ``nr_code`` sits beside an unused slot with the
marker's text (the seqstatf ledger row, TX-AUD-20261010-094). Both routes give the same
object; real states keep R's counts and the missing cell is counted only on request.
Expected values: R's output from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from r_goldens_integrated_audit import r_numbers, r_texts

import traminex as tx
from traminex.sequences import STSList

_DATA = pd.DataFrame({"a": ["A", None], "b": ["B", "A"], "c": [None, "A"]})


def _seqdef_object():
    return tx.seqdef(_DATA, alphabet=["A", "B", "*"])


def _hand_built():
    # Codes 3 and 4 are external nr and void; slot 2 ("*") is used by no cell.
    return STSList(
        data=np.array([[0, 1, 4], [3, 0, 0]]),
        alphabet=["A", "B", "*"],
        nr="*",
        void="%",
        nr_code=3,
        void_code=4,
    )


def test_r_counts_the_missing_cell_under_the_declared_entry():
    states = r_texts("seqdef_alphabet_entry_named_nr", "statf_states")
    freq = dict(zip(states, r_numbers("seqdef_alphabet_entry_named_nr", "statf_freq")))
    assert r_texts("seqdef_alphabet_entry_named_nr", "alphabet") == ["A", "B", "*"]
    cells = r_texts("seqdef_alphabet_entry_named_nr", "cells")
    assert freq["*"] == cells.count("*") == 1  # R's "state" is the missing cell


def test_seqdef_reads_the_entry_as_the_marker():
    states = r_texts("seqdef_alphabet_entry_named_nr", "statf_states")
    freq = dict(zip(states, r_numbers("seqdef_alphabet_entry_named_nr", "statf_freq")))
    x = _seqdef_object()
    assert list(tx.alphabet(x)) == ["A", "B"]
    assert x.nr == "*" and x.alphabet[int(x.nr_code)] == "*"
    statf = tx.seqstatf(x)
    assert list(statf.index) == ["A", "B"]
    assert statf["Freq"].tolist() == [freq["A"], freq["B"]]
    with_missing = tx.seqstatf(x, include_missing=True)
    assert with_missing.loc["*", "Freq"] == freq["*"]


def test_a_hand_built_object_follows_the_same_rule():
    seqdef_object, hand_built = _seqdef_object(), _hand_built()
    canonical = hand_built._canonicalized()
    assert canonical.alphabet == seqdef_object.alphabet == ["A", "B", "*", "%"]
    assert (canonical.nr_code, canonical.void_code) == (
        seqdef_object.nr_code,
        seqdef_object.void_code,
    )
    assert canonical.data.tolist() == seqdef_object.data.tolist()
    assert list(tx.alphabet(hand_built)) == list(tx.alphabet(seqdef_object)) == ["A", "B"]
    assert tx.seqstatf(hand_built).equals(tx.seqstatf(seqdef_object))


def test_a_used_slot_spelled_like_the_marker_stays_a_real_state():
    # Control (TX-AUD-20261010-034): real "*" cells keep their state; the marker is renamed.
    x = STSList(data=np.array([[0, 2, 3], [2, 2, 0]]), alphabet=["A", "B", "*"], nr="*", nr_code=3)
    assert "*" in tx.alphabet(x)
    assert tx.seqstatf(x).loc["*", "Freq"] == 3
