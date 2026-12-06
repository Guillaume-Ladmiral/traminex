"""Weighted dissrf's R2 has a weighted total, correcting R (TX-INT-20261122-023).

R's dissrf divides the weighted within-group sum (``sum(weights * dist^pow)`` per group) by
the unweighted ``sum(gmedoid.dist^pow)`` (dissrf.R:59, 164-167). With x = 0, 1, 2, 10, 11, 12,
k = 2 and a weight of 1000 on the last case, both group medoids are the global medoid, so
the groups explain nothing and R2 must be 0; R gives 0.994 (generator rows
dissrf_weighted_r2). The total is now weighted with the same normalised weights; unweighted
fits, whose weights are all 1, are unchanged.
"""

from __future__ import annotations

import numpy as np
from r_goldens_integrated_audit import r_numbers

import traminex as tx

_X = np.array([0, 1, 2, 10, 11, 12], dtype=float)
_D = np.abs(_X[:, None] - _X[None])


def test_groups_with_the_global_medoid_explain_nothing():
    assert r_numbers("dissrf_weighted_r2", "R2")[0] > 0.99  # R's value
    result = tx.dissrf(_D, k=2, weights=[1, 1, 1, 1, 1, 1000], sortv=np.arange(1, 7))
    medoids = (np.asarray(result["medoids"], dtype=int) + 1).tolist()
    assert medoids == r_numbers("dissrf_weighted_r2", "medoids").astype(int).tolist()
    assert abs(result["R2"]) < 1e-12


def test_weighted_r2_equals_the_replicated_unweighted_definition():
    # Integer weights: R2 = 1 - sum_w d(case, own medoid) / sum_w d(case, global medoid).
    weights = np.array([2, 1, 3, 1, 2, 1], dtype=float)
    result = tx.dissrf(_D, k=2, weights=weights, sortv=np.arange(1, 7))
    w = 6 * weights / weights.sum()
    global_medoid = int(np.argmin((_D * w[None, :]).sum(axis=1)))
    residual = sum(
        float(np.sum(group_w * dist))
        for group_w, dist in zip(result["weights_list"], result["dist_list"])
    )
    expected = 1 - residual / float(np.sum(w * _D[:, global_medoid]))
    assert np.isclose(result["R2"], expected, rtol=1e-12)


def test_representable_f_upper_tail_at_high_separation():
    # F(1, 18) has a beta upper tail at 18 / (18 + F).
    from scipy.special import betainc

    people = np.r_[np.arange(10), 10000 + np.arange(10)]
    distances = np.abs(people[:, None] - people)
    result = tx.dissrf(distances, k=2, sortv=np.arange(20))
    f = result["Fstat"]
    expected = betainc(9, 0.5, 18 / (18 + f))
    assert 0 < expected < 1e-16
    np.testing.assert_allclose(result["pvalue"], expected, rtol=1e-12, atol=0)
