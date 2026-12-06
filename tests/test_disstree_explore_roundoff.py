"""Classical MDS drops round-off eigenvalues in the exploratory tree (TX-INT-20261122-010).

For Euclidean 2-D data the double-centred Gram matrix has two real eigenvalues and others of
order 1e-15. ``disstree_fit`` kept every positive one, so with the default five components
the tree could split on noise axes, and ``disstree_predict`` on the training distances
(which re-projects them) disagreed with the fitted model for 6 of 24 cases. Eigenvalues
below ``n * eps * max(eigenvalue)`` are now treated as zero.
"""

from __future__ import annotations

import numpy as np
import pytest

import traminex as tx

pytest.importorskip("sklearn")


def _planar(n=24):
    rng = np.random.default_rng(0)
    points = rng.normal(size=(n, 2))
    D = np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1))
    return D, (points[:, 0] > 0).astype(int)


def test_round_off_components_are_dropped():
    D, y = _planar()
    result = tx.disstree_fit(D, y, n_components=5, min_samples_leaf=1)
    assert result.eigvals.size == 2
    assert np.all(result.coords[:, 2:] == 0)


def test_predicting_the_training_distances_matches_the_fit():
    D, y = _planar()
    result = tx.disstree_fit(D, y, n_components=5, min_samples_leaf=1)
    fitted = result.model.predict(result.coords)
    assert int((tx.disstree_predict(result, D) != fitted).sum()) == 0


@pytest.mark.parametrize("shape", [(), (24,), (2, 23), (2, 24, 1)])
def test_predict_rejects_wrong_rank_or_width(shape):
    D, y = _planar()
    tree = tx.disstree_fit(D, y, n_components=2)
    with pytest.raises(ValueError, match=r"D_new must be \(n_new, n_train\)"):
        tx.disstree_predict(tree, np.zeros(shape))
    np.testing.assert_array_equal(
        tx.disstree_predict(tree, D[[3, 1]]), tree.model.predict(tree.coords[[3, 1]])
    )
