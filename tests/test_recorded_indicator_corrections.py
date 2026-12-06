"""Corrections of R that traminex already made in area E, recorded and pinned.

Each case is an R failure on valid input; traminex's value equals what R itself gives for
the same rows in a data set R can handle (the controls of
``make_goldens_integrated_audit_fixes.R``).

- TX-INT-20261122-032: ``seqpolyads(a = 2)`` with n != T. R draws T random sequences per
  role but indexes them in blocks of n (seqpolyads.R:154), pairing a role with itself: 15 of
  20 random distances are 0. With n = T, R pairs the roles and every distance is 4.
- TX-INT-20261122-034: ``seqfposend`` when every sequence is a single spell: R returns one
  value instead of one per sequence.
- TX-INT-20261122-040: ``seqtab`` of sequences of length 1: R stops ("invalid 'times'
  argument").
- Reviewer item G6-06: ``seqprecarity``, ``seqinsecurity`` and ``seqidegrad`` (TRATEDSS,
  FREQ) stop when every sequence is a single spell ("undefined columns selected"), and
  ``seqlogp(prob = "freq", begin = "freq", with.missing = TRUE)`` stops on data without a
  missing cell ("subscript out of bounds").
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers, r_value

import traminex as tx


def test_seqpolyads_pairs_the_roles_of_each_draw():
    r_blocks = r_numbers("seqpolyads_a2_blocks", "random_dist")
    assert int((r_blocks == 0).sum()) == 15  # R's self-pairing
    r_correct = r_numbers("seqpolyads_a2_blocks", "random_dist_n_equals_T")
    first = tx.seqdef(np.full((5, 4), "a"), alphabet=["a", "b"])
    second = tx.seqdef(np.full((5, 4), "b"), alphabet=["a", "b"])
    result = tx.seqpolyads([first, second], a=2, T=20, s=1)
    assert np.ravel(result["random.dist"]).tolist() == r_correct.tolist()
    assert (
        np.ravel(result["observed.dist"]).tolist()
        == r_numbers("seqpolyads_a2_blocks", "observed_dist").tolist()
    )


def test_seqfposend_gives_one_value_per_single_spell_sequence():
    assert r_numbers("seqfposend_single_spells", "values").tolist() == [4.0]  # R: one value
    x = tx.seqdef([list("BBBB"), list("BBBB"), list("AAAA")])
    expected = r_numbers("seqfposend_single_spells", "with_transition_row")[:3]
    assert np.ravel(tx.seqfposend(x, "B")).tolist() == expected.tolist()


def test_seqtab_counts_sequences_of_length_one():
    assert r_value("seqtab_length_one", "error") == "invalid 'times' argument"
    cells = ["A", "B", "A"]
    table = tx.seqtab(tx.seqdef([[cell] for cell in cells])).attrs["freq"]
    counts = Counter(cells)
    assert table["Freq"].to_dict() == {f"{state}/1": float(n) for state, n in counts.items()}


@pytest.mark.parametrize("method", ["TRATEDSS", "FREQ"])
@pytest.mark.parametrize("function", ["seqprecarity", "seqinsecurity", "seqidegrad"])
def test_indicators_on_single_spell_sequences(method, function):
    assert r_value(f"single_spell_{method}", function) == "undefined columns selected"
    x = tx.seqdef([list("AAA"), list("BBB"), list("CCC")])
    expected = r_numbers(f"single_spell_{method}", f"{function}_with_transition_row")[:3]
    values = np.ravel(np.asarray(getattr(tx, function)(x, method=method), dtype=float))
    np.testing.assert_allclose(values, expected, rtol=0, atol=1e-12)


def test_seqlogp_with_missing_on_data_without_missing_cells():
    assert r_value("seqlogp_with_missing_clean", "freq_freq") == "subscript out of bounds"
    x = tx.seqdef([list("BBAA"), list("ABBB"), list("AAAA")])
    expected = r_numbers("seqlogp_with_missing_clean", "freq_freq_without_missing")
    values = np.ravel(tx.seqlogp(x, prob="freq", begin="freq", include_missing=True))
    np.testing.assert_allclose(values, expected, rtol=1e-15, atol=0)
