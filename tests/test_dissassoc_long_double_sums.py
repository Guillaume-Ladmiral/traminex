"""dissassoc's group table and statistics equal R's bit for bit (reviewer item G7-02).

R sums group weights, the weight total, weighted means and residual sums of squares with
``sum()`` and ``mean()``, in a long double. traminex used NumPy's double sums, so on random
weights group n and discrepancy differed from R in the last bit in about a third of the
values and Bartlett's statistic by up to 1.6e-11 relative (probes/F/pG702.before.out; 30
cases). They now use R's sums (``_rsum.r_sum``, ``_rsum.r_mean``). Expected values: R's
output for six random cases from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_matrix, r_numbers, r_texts

import traminex as tx


@pytest.mark.parametrize("trial", range(1, 7))
def test_group_table_and_statistics_match_r_exactly(trial):
    case = f"dissassoc_long_double_{trial}"
    result = tx.dissassoc(
        r_matrix(case, "diss"),
        np.array(r_texts(case, "group")),
        weights=r_numbers(case, "weights"),
        R=1,
        weight_permutation="diss",
    )
    assert result.groups["n"].tolist() == r_numbers(case, "groups_n").tolist()
    assert result.groups["discrepancy"].tolist() == r_numbers(case, "groups_disc").tolist()
    expected = r_numbers(case, "stat")
    ours = result.stat["t0"].to_numpy()
    both = ~np.isnan(expected)
    assert np.array_equal(np.isnan(ours), ~both)
    assert ours[both].tolist() == expected[both].tolist()
