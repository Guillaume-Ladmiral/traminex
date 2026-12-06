"""Entropy of a constant distribution is +0.0, not -0.0 (TX-INT-20261122-051).

The entropy -sum(p * log(p)) of a single state is the negation of 0.0, so seqient,
entropy() and seqstatd's Entropy column returned -0.0, and so did the
normalised per-sequence entropy of seqtree's summary features. -0.0 compares equal to 0 but
prints as "-0.0", changes the sign of a division (1 / -0.0 is -inf) and differs as text. R
prints 0. Expected value: the definition, H = 0 for a degenerate distribution.
"""

from __future__ import annotations

import numpy as np

import traminex as tx

_CONSTANT = tx.seqdef([list("AAAA"), list("AAAA")], alphabet=["A", "B"])


def _positive_zero(values) -> bool:
    values = np.ravel(np.asarray(values, dtype=float))
    return bool(np.all(values == 0.0) and not np.any(np.signbit(values)))


def test_seqient_of_a_constant_sequence_is_positive_zero():
    assert _positive_zero(tx.seqient(_CONSTANT))
    assert _positive_zero(tx.seqient(_CONSTANT, norm=False))


def test_entropy_and_seqstatd_of_a_constant_cross_section_are_positive_zero():
    assert _positive_zero([tx.entropy(_CONSTANT)])
    assert _positive_zero(tx.seqstatd(_CONSTANT)["Entropy"])


def test_varied_sequences_keep_their_entropy():
    mixed = tx.seqdef([list("ABAB"), list("AAAA")], alphabet=["A", "B"])
    assert np.allclose(np.ravel(tx.seqient(mixed)), [1.0, 0.0])


def test_seqtree_summary_entropy_feature_is_positive_zero():
    from traminex.seqtree_explore import _features_from_sequences

    features, names = _features_from_sequences(_CONSTANT, kind="summary")
    assert _positive_zero(features[:, names.index("entropy_norm")])
