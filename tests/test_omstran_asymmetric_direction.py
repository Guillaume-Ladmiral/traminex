"""OMstran applies asymmetric substitution costs in R's direction (TX-INT-20261122-013).

R pastes the state labels of each transition with ``"@@@@TraMineRSep@@@@"`` and lets
``seqdef`` derive the transition alphabet, so the transitions follow the collation of
those texts; entry ``(i, j)``, ``i < j`` in that alphabet, takes ``sm[state_i, state_j]``
and is mirrored (``seqdist-OMstran.R:23, 63-67, 126-139``). traminex ordered the
transitions by integer code, so with an asymmetric matrix it read the other direction for
some pairs (first row 0, 2.5, 1.3043, 2.1739, 1.7826 where R gives 0, 2.3696, 1.3043,
2.1739, 1.6739). Expected values: R's full matrices from
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import pytest
from r_goldens_integrated_audit import r_matrix

from traminex import seqdef, seqdist

ROWS = [list("cabba"), list("bacbc"), list("bcbba"), list("abccb"), list("bcabc")]
SM = np.array([[0, 1.9, 0.6], [2.3, 0, 1.2], [0.7, 0.7, 0]], dtype=float)


def _distances(transindel, previous, sm=SM):
    x = seqdef(pd.DataFrame(ROWS, dtype=object), alphabet=["b", "c", "a"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return seqdist(
            x, "OMstran", subm=sm, indel=1, otto=0.5, transindel=transindel, previous=previous
        )


@pytest.mark.parametrize("transindel", ["constant", "subcost"])
@pytest.mark.parametrize("previous", [False, True])
def test_asymmetric_omstran_matches_r(transindel, previous):
    expected = r_matrix(f"omstran_asym_{transindel}_previous{str(previous).upper()}")
    np.testing.assert_allclose(_distances(transindel, previous), expected, rtol=0, atol=1e-12)


@pytest.mark.parametrize("previous", [False, True])
def test_control_symmetric_costs_do_not_depend_on_the_transition_order(previous):
    symmetric = (SM + SM.T) / 2
    result = _distances("subcost", previous, symmetric)
    np.testing.assert_allclose(result, result.T, rtol=0, atol=0)
