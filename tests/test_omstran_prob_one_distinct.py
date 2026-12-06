"""OMstran with transindel="prob" returns zeros for one distinct sequence (TX-INT-20261122-064).

With a single distinct sequence every distance is 0, and R returns the zero matrix even
when the sequences have no transition (length 1). traminex refused such data because no
transition rate can be estimated; R stops only when two or more distinct sequences have no
transition ("undefined columns selected"), and traminex keeps refusing that case. Expected
outcomes: R's, from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from r_goldens_integrated_audit import r_value

import traminex as tx


def _distances(rows):
    x = tx.seqdef(rows, alphabet=["A", "B"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return tx.seqdist(x, "OMstran", otto=0.4, transindel="prob", subm="CONSTANT")


def _r_zeros(case: str, size: int) -> np.ndarray:
    outcome = r_value(case, "outcome")
    assert outcome.startswith("distances:")
    return np.array([float(v) for v in outcome[10:].split()]).reshape(size, size)


def test_one_distinct_length_one_sequence_gives_rs_zero_matrix():
    np.testing.assert_array_equal(
        _distances([["A"], ["A"], ["A"]]), _r_zeros("omstran_prob_one_distinct_length1", 3)
    )


def test_control_one_distinct_longer_sequence_gives_zeros_too():
    np.testing.assert_array_equal(
        _distances([list("ABA"), list("ABA")]), _r_zeros("omstran_prob_one_distinct_length3", 2)
    )


def test_two_distinct_sequences_without_transitions_stay_refused_as_r_stops():
    assert r_value("omstran_prob_two_distinct_length1", "outcome").startswith("error:")
    with pytest.raises(ValueError, match="needs transition rates"):
        _distances([["A"], ["B"], ["A"]])
