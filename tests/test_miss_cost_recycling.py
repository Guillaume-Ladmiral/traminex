"""seqcost recycles a miss_cost vector as R does (reviewer item G4B-02).

R assigns ``miss.cost`` to the missing state's row and column of the cost array
(``seqcost.R:267-270``), recycling a vector whose length divides the number of cells
and stopping otherwise. traminex accepted only a scalar or one value per real state.
Expected values: R's cost matrices and message from
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import re

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers, r_value

import traminex as tx
from traminex.distances.python_kernels import CostDiagnosticMessage


def _data():
    rows = [list("ABCD"), ["B", None, "D", "A"], list("CDAB"), ["D", "A", None, "C"], list("AABB")]
    return tx.seqdef(rows, alphabet=list("ABCD"))


def test_a_length_two_miss_cost_is_recycled():
    costs = tx.seqcost(_data(), "TRATE", with_missing=True, miss_cost=[1, 2], miss_cost_fixed=True)
    expected = r_numbers("miss_cost_recycled", "sm").reshape(5, 5, order="F")
    np.testing.assert_allclose(np.asarray(costs["sm"], dtype=float), expected, rtol=0, atol=1e-12)


def test_a_length_two_miss_cost_is_recycled_over_time_varying_costs():
    # These costs break the triangle inequality at position 1; R prints the same diagnostic.
    with pytest.warns(CostDiagnosticMessage, match="triangle inequality"):
        costs = tx.seqcost(
            _data(),
            "TRATE",
            with_missing=True,
            miss_cost=[1, 2],
            miss_cost_fixed=True,
            time_varying=True,
        )
    shape = tuple(int(v) for v in r_numbers("miss_cost_recycled_time_varying", "dim"))
    expected = r_numbers("miss_cost_recycled_time_varying", "sm").reshape(shape, order="F")
    np.testing.assert_allclose(np.asarray(costs["sm"], dtype=float), expected, rtol=0, atol=1e-12)


def test_a_length_that_does_not_divide_the_cells_is_refused_with_rs_message():
    with pytest.raises(ValueError, match=re.escape(r_value("miss_cost_length3", "error"))):
        tx.seqcost(_data(), "TRATE", with_missing=True, miss_cost=[1, 2, 3], miss_cost_fixed=True)
