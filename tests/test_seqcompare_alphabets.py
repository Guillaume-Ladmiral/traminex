"""seqCompare combines the two objects as R's rbind.stslist does (TX-INT-20261122-025, -026).

R stacks the larger group first and ``rbind.stslist`` compares the real alphabets (the
missing marker is not a state) and keeps the first object's alphabet unless the second's
is longer (``stslist-methods.R:111-119``; ``seqCompare.R:143-155, 201``). traminex compared
codebooks that include the marker, refusing objects whose real alphabets agree when one
had missing cells (025), and took the second object's order for equal state sets, so an
explicit cost matrix was applied to the wrong states (026). Expected values: R's
``seqCompare`` from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import warnings

import numpy as np
from r_goldens_integrated_audit import r_numbers

import traminex as tx
from traminex.distances.python_kernels import CostDiagnosticMessage

CMP_A = ["AABCCA", "ABBAAA", "BBAACC", "AAABBB", "CAAABB", "ABCABC"]
CMP_B = ["CCBAAB", "BCCCAA", "CBACBA", "CCCBBA"]
SM = np.array([[0, 1, 5], [1, 0, 2], [5, 2, 0]], dtype=float)


def _lrt(result):
    return np.asarray(result, dtype=float).ravel()


def test_equal_state_sets_keep_the_larger_groups_order():
    a = tx.seqdef([list(row) for row in CMP_A], alphabet=["A", "B", "C"])
    b = tx.seqdef([list(row) for row in CMP_B], alphabet=["C", "B", "A"])
    for first, second, case in ((a, b, "seqcompare_order_ab"), (b, a, "seqcompare_order_ba")):
        with warnings.catch_warnings():
            # The matrix breaks the triangle inequality; R prints the same diagnostic.
            warnings.simplefilter("ignore", CostDiagnosticMessage)
            result = tx.seqCompare(first, second, s=0, method="OM", subm=SM, indel=3, stat="LRT")
        np.testing.assert_allclose(_lrt(result), r_numbers(case, "lrt"), rtol=0, atol=1e-9)


def test_missing_cells_do_not_count_as_an_alphabet_state():
    a = tx.seqdef([list("ABA"), ["A", None, "B"], list("BBA"), list("AAA"), list("BAB")])
    b = tx.seqdef([list("ACB"), list("CCB"), list("BAC"), list("ABC")])
    result = tx.seqCompare(
        a, b, s=0, method="OM", subm="CONSTANT", indel=1, with_missing=True, stat="LRT"
    )
    np.testing.assert_allclose(
        _lrt(result), r_numbers("seqcompare_missing_alphabet", "lrt"), rtol=0, atol=1e-9
    )
