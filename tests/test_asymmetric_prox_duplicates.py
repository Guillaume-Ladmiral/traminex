"""NMS and SVRspell with an asymmetric prox give identical rows identical distances (TX-INT-20261122-014).

TraMineR computes every distance on the distinct sequences, in first-occurrence order,
and copies each value to the duplicates. traminex did that for asymmetric substitution
costs only: with an asymmetric ``prox`` it evaluated every ``i < j`` pair, so a
duplicated row met the third row in the other direction (NMS 13.231402 vs 11.858330).
Expected values: R's full matrices from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_matrix

from traminex import seqdef, seqdist

ROWS = ["AABBCA", "BBCCAB", "CABCAB", "BBCCAB"]
PROX = np.array([[1, 0.7, 0.1], [0, 1, 0.9], [0, 0, 1]], dtype=float)


@pytest.mark.parametrize(
    "method,case",
    [("NMS", "nms_asym_prox_duplicate"), ("SVRspell", "svrspell_asym_prox_duplicate")],
)
def test_asymmetric_prox_matches_r_with_a_duplicated_row(method, case):
    x = seqdef([list(row) for row in ROWS])
    result = seqdist(x, method, prox=PROX, kweights=np.ones(6))
    np.testing.assert_allclose(result, r_matrix(case), rtol=0, atol=1e-10)
    np.testing.assert_array_equal(result[1], result[3])


@pytest.mark.parametrize("method", ["NMS", "SVRspell"])
def test_control_symmetric_prox_is_unchanged_by_row_order(method):
    symmetric = (PROX + PROX.T) / 2
    x = seqdef([list(row) for row in ROWS])
    result = seqdist(x, method, prox=symmetric, kweights=np.ones(6))
    np.testing.assert_array_equal(result[1], result[3])
    np.testing.assert_array_equal(result, result.T)
