"""seqdomassoc's V with an empty margin, recorded and pinned (TX-INT-20261122-033).

With ``struct_zero=False`` and a declared state no sequence uses, the cross table has an
empty margin. R's ``loglin`` then gives a NaN Pearson statistic (0/0 cells) and seqdomassoc
drops ``v`` and ``p(v)``, keeping df, LRT and p(LRT) (R's columns from
``make_goldens_integrated_audit_fixes.R``). traminex counts those cells as no deviation and
reports V (1 here: the observed states are perfectly associated) and p(v) with the same
unadjusted df as the LRT row. Recorded on the seqdomassoc ledger row.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from r_goldens_integrated_audit import r_numbers, r_texts
from scipy.stats import chi2

import traminex as tx


def _domains():
    a = pd.DataFrame([list(s) for s in ("aabb", "abab", "bbaa", "aaab", "baba", "abba")])
    b = pd.DataFrame([list(s) for s in ("xxyy", "xyxy", "yyxx", "xxxy", "yxyx", "xyyx")])
    return tx.seqdef(a, alphabet=["a", "b", "c"]), tx.seqdef(b, alphabet=["x", "y"])


def test_r_drops_v_and_traminex_reports_it():
    assert r_texts("seqdomassoc_empty_margin", "columns") == ["df", "LRT", "p(LRT)"]
    df, lrt, p_lrt = r_numbers("seqdomassoc_empty_margin", "row")
    result = tx.seqdomassoc(list(_domains()), struct_zero=False, assoc=("LRT", "V"))
    row = result.iloc[0]
    assert row["df"] == df
    np.testing.assert_allclose([row["LRT"], row["p(LRT)"]], [lrt, p_lrt], rtol=1e-5)
    # V of the observed 2 x 2 association, and p(v) from Pearson's X2 = n V^2 with R's df.
    assert row["v"] == 1.0
    np.testing.assert_allclose(row["p(v)"], chi2.sf(24.0, df), rtol=1e-12)
