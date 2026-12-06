"""Cells spelled like the nr marker, downstream in seqdist (TX-INT-20261122-053).

The seqdef ledger row records that a cell spelled like nr is read as that marker
(TX-AUD-20261019-005). Its downstream boundary: R's object then breaks
``seqdist(method = "HAM", with.missing = TRUE)``, which stops with "invalid 'labels';
length 6 should be 1 or 5" (generator row nr_spelled_cells_ham), while traminex computes
the distances; recorded on the seqdef and seqdist rows. Expected value: the definition
(A,* and *,B differ at both positions: HAM 2).
"""

from __future__ import annotations

import numpy as np
from r_goldens_integrated_audit import r_value

import traminex as tx


def test_r_stops_and_traminex_computes_ham():
    assert "invalid 'labels'" in r_value("nr_spelled_cells_ham", "error")
    x = tx.seqdef(np.array([["A", "*"], ["*", "B"]], dtype=object))
    distances = np.asarray(tx.seqdist(x, method="HAM", with_missing=True), dtype=float)
    np.testing.assert_array_equal(distances, [[0.0, 2.0], [2.0, 0.0]])
