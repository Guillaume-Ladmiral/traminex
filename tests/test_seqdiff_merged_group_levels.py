"""seqdiff merges numeric group values equal to 15 digits, as R's factor() does (TX-INT-20261122-067).

R's factor() names a numeric level by ``as.character`` (15 significant digits), so 1 and
1.0000000000000002 are one level "1". seqdiff matched values against levels by value, which
gave two columns named "1". Expected: R's columns from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

from r_goldens_integrated_audit import r_texts

import traminex as tx


def test_one_column_per_r_level():
    x = tx.seqdef(
        [list("AABB"), list("ABBB"), list("BBAA"), list("AAAB"), list("BABB"), list("ABAB")]
    )
    group = [1.0, 1.0000000000000002, 2.0, 2.0, 1.0, 2.0]
    result = tx.seqdiff(x, group=group, cmprange=(0, 1), seqdist_args={"method": "HAM"})
    assert list(result["discrepancy"].columns) == r_texts("seqdiff_merged_levels", "columns")
