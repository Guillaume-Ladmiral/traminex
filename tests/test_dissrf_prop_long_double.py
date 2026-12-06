"""dissrf's proportional groups use R's long-double sums (TX-INT-20261122-022).

R normalises the weights with ``sum()`` and places the group boundaries on ``cumsum()`` of
the sorted weights, both accumulated in a long double (dissrf.R:42-47, 95). traminex used
double sums, so with the weights below the cumulative sum at the second boundary was
6.000000000000002 instead of 6 and the groups were [1-4], [4-6], [6-9] where R's are [1-4],
[4-7], [7-9]. Expected values: R's groups and medoids from
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
from r_goldens_integrated_audit import r_numbers

import traminex as tx


def test_groups_and_medoids_follow_r():
    x = np.arange(1, 10, dtype=float)
    D = np.abs(x[:, None] - x[None])
    result = tx.dissrf(D, k=3, weights=[0.9, 0.5, 0.1, 0.7, 0.2, 0.8, 0.7, 0.3, 0.6], sortv=x)
    starts = [int(np.min(index)) + 1 for index in result["index_list"]]
    ends = [int(np.max(index)) + 1 for index in result["index_list"]]
    assert starts == r_numbers("dissrf_prop_long_double", "start").astype(int).tolist()
    assert ends == r_numbers("dissrf_prop_long_double", "end").astype(int).tolist()
    medoids = (np.asarray(result["medoids"], dtype=int) + 1).tolist()
    assert medoids == r_numbers("dissrf_prop_long_double", "medoids").astype(int).tolist()


def test_rf_common_rescaling_preserves_case_normalized_weights_and_fit():
    points = np.array([0, 1, 2, 3, 7, 10])
    distances = np.abs(points[:, None] - points) / 10
    for scale in (1.0, 1e305, 1e308, np.nextafter(0.0, 1.0)):
        result = tx.dissrf(distances, weights=np.full(6, scale), k=2, sortv=np.arange(6))
        np.testing.assert_equal(result["medoids"], [1, 4])
        np.testing.assert_allclose(result["R2"], 8 / 17)
        np.testing.assert_allclose(result["Fstat"], 32 / 9)
        np.testing.assert_allclose(result["pvalue"], 0.1324189191025335, rtol=1e-6)
        assert result["sizes"]["wsum"] == 6
        assert result["sizes"]["gsize"] == 3
