"""weighted_pairwise_sum's orientation, as documented (TX-INT-20261122-038).

``weighted_pairwise_sum`` sums ``w_i * w_j * D[i, j]`` over ``i < j``, the upper triangle,
as its formula says. Its docstring also said it equals R's ``tmrWeightedInertiaDist`` before
normalisation, but that routine adds ``w[j] * w[i] * D[j, i]``, the lower triangle
(weightedinertia.cpp:28-29), so the two differ for an asymmetric matrix (6 against 60 here).
The behaviour is kept, because weightedcluster consumes it with symmetric matrices and
``weighted_inertia`` already passes ``D.T`` to match R; the docstring now states the
equivalence correctly: R's sum is ``weighted_pairwise_sum(D.T)``. R's raw sums come from
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers

import traminex as tx

_D = np.array([[0, 1, 2], [10, 0, 3], [20, 30, 0]], dtype=float)


def _upper(D, w):
    return sum(w[i] * w[j] * D[i, j] for i in range(len(w)) for j in range(i + 1, len(w)))


@pytest.mark.parametrize("weights", [[1.0, 1.0, 1.0], [0.5, 2.0, 3.0]])
def test_asymmetric_input(weights):
    w = np.asarray(weights)
    r_sum = r_numbers("weighted_inertia_dist_" + "_".join(f"{v:g}" for v in w), "raw_sum")[0]
    assert tx.weighted_pairwise_sum(_D, weights=w) == pytest.approx(_upper(_D, w), rel=1e-15)
    assert tx.weighted_pairwise_sum(_D.T, weights=w) == pytest.approx(r_sum, rel=1e-15)
    assert tx.weighted_inertia(_D, weights=w) == pytest.approx(r_sum / w.sum(), rel=1e-15)


def test_symmetric_input_reads_the_same_either_way():
    S = _D + _D.T
    w = np.array([0.5, 2.0, 3.0])
    assert tx.weighted_pairwise_sum(S, weights=w) == tx.weighted_pairwise_sum(S.T, weights=w)


def test_the_docstring_names_the_r_equivalent():
    doc = tx.weighted_pairwise_sum.__doc__ or ""
    assert "weighted_pairwise_sum(D.T" in doc and "lower triangle" in doc
