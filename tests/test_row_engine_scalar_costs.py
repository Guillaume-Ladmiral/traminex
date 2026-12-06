"""The private row engine takes a NumPy scalar substitution cost (reviewer item G4A-06).

The public ``pairwise``, ``seqdist`` and ``pairwise_between_sets`` convert ``subm`` first,
but the row engine they and the void route share tested ``isinstance(subm, (int, float))``,
so a NumPy or 0-d scalar reached matrix indexing and failed ("too many indices for array").
The expected value is the result for the same cost as a Python float.
"""

from __future__ import annotations

import numpy as np
import pytest

from traminex.distances import python_kernels as kernels

ROWS = [np.array([0, 1, 1, 2]), np.array([1, 0, 2]), np.array([2, 2, 1, 0, 1])]
OPTIONS = {
    "OM": {"indel": 1.0},
    "OMLOC": {"expcost": 0.5, "context": 0.5},
    "OMSPELL": {"indel": 1.0, "expcost": 0.5},
    "OMSLEN": {"indel": 1.0},
    "TWED": {"nu": 0.5, "h": 0.5},
}


@pytest.mark.parametrize("method", sorted(OPTIONS))
@pytest.mark.parametrize(
    "cost", [np.int64(2), np.float32(2.0), np.array(2.0)], ids=["int64", "float32", "zero-d"]
)
def test_numpy_scalar_cost_equals_the_python_float(method, cost):
    expected = kernels._pairwise_rows(ROWS, method, dict(OPTIONS[method], subm=2.0))
    result = kernels._pairwise_rows(ROWS, method, dict(OPTIONS[method], subm=cost))
    np.testing.assert_array_equal(result, expected)
