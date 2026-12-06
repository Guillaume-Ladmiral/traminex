"""disstree sums weights as R does (TX-INT-20261122-031).

R sums the population and each node's weights in a long double. traminex's split search
already did (``_r_sum``), but the population total (behind a fractional ``min_size``) and
each node's ``n`` used NumPy's double sum: with weights 9.5e15, 1, 1, 499999999999998.0625,
1, 1 the root n was 1e16 instead of R's 10000000000000002, and the tree split where R's
does not. Expected values: R's tree from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from r_goldens_integrated_audit import r_numbers

import traminex as tx


def test_root_size_and_split_follow_r():
    g = np.array([0, 0, 0, 1, 1, 1])
    D = np.where(g[:, None] == g[None, :], 1.0, 5.0)
    np.fill_diagonal(D, 0)
    weights = np.array([9.5e15, 1, 1, 499999999999998.0625, 1, 1])
    tree = tx.disstree(
        D,
        pd.DataFrame({"x": ["a", "a", "a", "b", "b", "b"]}),
        weights=weights,
        min_size=0.05,
        max_depth=2,
        R=1,
        weight_permutation="diss",
    )
    assert tree.root.info["n"] == r_numbers("disstree_long_double_weights", "root_n")[0]
    assert (tree.root.split is None) == bool(
        r_numbers("disstree_long_double_weights", "root_is_leaf")[0]
    )
