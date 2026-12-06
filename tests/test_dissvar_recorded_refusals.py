"""dissvar's refusals that R does not make, recorded and pinned (TX-INT-20261122-041).

R's dissvar recycles three weights over four cases (giving 0.3889) and computes 0 for a
2 x 3 matrix (R's values from ``make_goldens_integrated_audit_fixes.R``). Neither is a
discrepancy of the data given: weights must be one per case and a dissimilarity matrix is
square. traminex refuses both with a clear message, deliberately; the ledger row records it.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers

import traminex as tx

_D = np.array([[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]], dtype=float)


def test_short_weights_are_refused_where_r_recycles_them():
    assert r_numbers("dissvar_lenient_input", "short_weights").size == 1  # R computes
    with pytest.raises(ValueError, match="weights must have one value per observation"):
        tx.dissvar(_D, weights=[1, 2, 3])


def test_a_non_square_matrix_is_refused_where_r_computes_zero():
    assert r_numbers("dissvar_lenient_input", "non_square").tolist() == [0.0]
    with pytest.raises(ValueError, match="diss must be a square dissimilarity matrix"):
        tx.dissvar(np.zeros((2, 3)))
