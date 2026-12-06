"""seqprecstart promotes an equivalent non-comparable state despite an NA placeholder
(reviewer item G1-OQ1; a recorded correction of R).

R's ``states.check`` accepts one NA in ``state.order`` and then tests
``length(unique(state.order)) < length(alphabet)`` before promoting a non-comparable state
that belongs to an equivalence class. Without the missing state the NA placeholder fills
that count, so D (equivalent to C) is not promoted and R returns NA for C and D, although C
is ordered first; with the missing state R promotes D and gives both 0.25. traminex does not
count the placeholder and gives 0.25 in both settings, the value of R's own promotion.
Expected values: R's costs from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
from r_goldens_integrated_audit import r_numbers

import traminex as tx

ROWS = [
    ["A", "B", None, "C", "D"],
    ["E", "E", "A", "B", None],
    ["C", "D", "E", "A", "B"],
    [None, "A", "B", "C", "D"],
]
OPTIONS = {"state_order": ["C", "A", "B", "E", None], "state_equiv": [["D", "C"]]}


def test_without_missing_the_placeholder_does_not_block_rs_promotion():
    result = np.asarray(
        tx.seqprecstart(tx.seqdef(ROWS), include_missing=False, **OPTIONS), dtype=float
    )
    r_without = r_numbers("seqprecstart_order_na_wmFALSE", "costs")
    r_with = r_numbers("seqprecstart_order_na_wmTRUE", "costs")
    assert np.isnan(r_without[2]) and np.isnan(r_without[3])  # R's defect: C and D are NA
    np.testing.assert_allclose(result, r_with[:5], rtol=0, atol=1e-12)  # R's promoted costs


def test_control_with_missing_matches_r():
    result = np.asarray(
        tx.seqprecstart(tx.seqdef(ROWS), include_missing=True, **OPTIONS), dtype=float
    )
    np.testing.assert_allclose(
        result, r_numbers("seqprecstart_order_na_wmTRUE", "costs"), rtol=0, atol=1e-12
    )
