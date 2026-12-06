"""seqtab sums pattern weights as R does, so exact ties stay ties (TX-INT-20261122-073).

R's seqtab takes ``tapply(weights, seqlist, sum)`` (long-double sums in data order), sorts
the frequencies, and divides by their long-double total (seqtab.R:43-46). traminex summed
with ``np.bincount`` in doubles, so three sequences weighted 0.1, 0.2 and 0.3 summed to
0.6000000000000001 and outranked one weighted 0.6: B/3 came first and the percentages were
not 50/50. Expected values: R's table from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import warnings

from r_goldens_integrated_audit import r_numbers, r_texts

import traminex as tx


def _table():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        s = tx.seqdef([list("BBB")] * 3 + [list("AAA")], weights=[0.1, 0.2, 0.3, 0.6])
    return tx.seqtab(s, idxs=0)


def test_a_long_double_tie_keeps_r_order_and_percentages():
    table = _table()
    freq = table.attrs["freq"]
    assert list(freq.index) == r_texts("seqtab_weight_tie", "patterns")
    assert freq["Freq"].tolist() == r_numbers("seqtab_weight_tie", "freq").tolist()
    assert freq["Percent"].tolist() == r_numbers("seqtab_weight_tie", "percent").tolist()
    assert list(table["sequence"]) == r_texts("seqtab_weight_tie", "patterns")


def test_nbseq_is_r_total():
    assert _table().attrs["nbseq"] == r_numbers("seqtab_weight_tie", "nbseq").tolist()[0]
