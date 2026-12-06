"""Two corrections of R in seqdist, recorded and pinned (TX-INT-20261122-056).

(a) ``refseq`` given as a row index after a repeated row: R indexes the distinct sequences
(``seqdist.R:512-513``), so with rows 1 and 2 identical ``refseq=3`` measures another
sequence for CHI2, EUCLID and OMstran. traminex returns the distances to row 3, R's own
full-matrix column. (b) SVRspell's square root of a squared distance that rounding makes
slightly negative: R returns NaN; the distance is 0. Expected values:
``make_goldens_integrated_audit_fixes.R`` (R's refseq vector, R's full-matrix column, R's NaN).
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers

import traminex as tx

ROWS = ["abca", "abca", "cbba", "bbaa", "aacc"]


@pytest.mark.parametrize("method", ["CHI2", "EUCLID", "OMstran"])
def test_refseq_index_after_a_repeated_row_measures_that_row(method):
    x = tx.seqdef([list(row) for row in ROWS], alphabet=list("abc"))
    options = {"subm": "CONSTANT", "otto": 0.5} if method == "OMstran" else {}
    result = np.asarray(tx.seqdist(x, method, refseq=3, **options), dtype=float).ravel()
    case = f"refseq_index_duplicate_{method.lower()}"
    np.testing.assert_allclose(result, r_numbers(case, "full_column3"), rtol=0, atol=1e-12)
    assert not np.allclose(result, r_numbers(case, "r_refseq3"))  # R's vector is another reference


def test_svrspell_rounding_negative_square_gives_zero_where_r_gives_nan():
    x = tx.seqdef([list("ABBBCCCD"), list("DCCCABBB")], alphabet=list("ABCD"))
    result = tx.seqdist(x, "SVRspell", tpow=0.37, kweights=[1] + [0] * 11)
    assert np.isnan(r_numbers("svrspell_rounding_negative", "distance12")[0])
    assert result[0, 1] == 0.0
