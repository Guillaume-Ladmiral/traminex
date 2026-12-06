"""Costs asymmetric below R's warning tolerance keep R's direction (TX-INT-20261122-003).

R warns about an asymmetric substitution matrix only beyond a tolerance (1e-7 times the
largest cost), but it evaluates every distance on the distinct sequences in
first-occurrence order whatever the costs, so identical rows always get identical
distances. traminex used the warning tolerance to decide whether that order mattered:
below it, a set evaluated every ``i < j`` pair, and a duplicated row met another in the
other direction (2.0000001 instead of R's 2). The routing test is now exact; the
warning keeps R's tolerance. The cross-set case of the 22 November audit (native OM with
``deduplicate=False``) is included. Expected values: R's matrices from
``make_goldens_integrated_audit_fixes.R``, and the direct pair costs.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest
from r_goldens_integrated_audit import r_matrix

import traminex as tx
from traminex import distances
from traminex.distances.python_kernels import CostDiagnosticMessage

NEAR = np.array([[0.0, 1.0], [1.0 + 5e-8, 0.0]])


@pytest.mark.parametrize(
    "method,options",
    [
        ("OM", {"subm": NEAR, "indel": 4.0}),
        ("HAM", {"subm": NEAR}),
        ("DHD", {"subm": np.repeat(NEAR[None], 2, axis=0)}),
    ],
)
def test_within_set_duplicates_follow_rs_first_occurrence_order(method, options):
    x = tx.seqdef([list("AA"), list("BB"), list("AA")], alphabet=["A", "B"])
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # no warning: the asymmetry is below R's tolerance
        result = tx.seqdist(x, method, **options)
    np.testing.assert_array_equal(result, r_matrix(f"near_asym_within_{method.lower()}"))


def test_low_level_pairwise_follows_the_same_order():
    codes = np.array([[0, 0], [1, 1], [0, 0]])
    result = distances.pairwise(codes, method="OM", subm=NEAR, indel=4.0)
    np.testing.assert_array_equal(result, r_matrix("near_asym_within_om"))


def test_cross_set_without_deduplication_keeps_each_direction():
    # The 22 November audit's native regression: every cell is the direct pair cost.
    x = np.array([[0, 0], [1, 1]], dtype=np.int32)
    result = distances.pairwise_between_sets(
        x, x, method="OM", indel=4.0, subm=NEAR, deduplicate=False
    )
    np.testing.assert_array_equal(result, 2 * NEAR)


def test_control_beyond_tolerance_still_warns():
    x = tx.seqdef([list("AA"), list("BB"), list("AA")], alphabet=["A", "B"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", CostDiagnosticMessage)  # R's triangle-inequality note
        with pytest.warns(UserWarning, match="Non-symmetric"):
            tx.seqdist(x, "OM", subm=np.array([[0.0, 1.0], [1.5, 0.0]]), indel=4.0)
