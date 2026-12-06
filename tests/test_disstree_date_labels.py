"""disstree labels date predictors with their dates (TX-INT-20261122-054).

A datetime64 predictor reached the factor step as epoch nanoseconds, so labels and rules read
``when %in% c('1.5781824e+18')`` (rounded to 15 digits). R factorises a Date or POSIXct
predictor by its text: ``when [2020-01-05]`` and, for a clock time, ``when [2020-01-05
10:30:00]``. Expected values: R's labels and rules from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from r_goldens_integrated_audit import r_texts

import traminex as tx

_POINTS = np.array([1, 1.2, 1.1, 5, 5.2, 5.1])
_D = np.abs(_POINTS[:, None] - _POINTS[None])


def _tree(stamps):
    when = pd.DataFrame({"when": pd.to_datetime(stamps)})
    return tx.disstree(_D, when, R=1, min_size=0.1, max_depth=2)


def test_date_labels_and_rules_match_r():
    tree = _tree(["2020-01-05"] * 3 + ["2021-03-01"] * 3)
    labels = sorted(set(tx.disstreeleaf(tree, label=True).tolist()))
    assert labels == r_texts("disstree_date_labels", "labels")
    assert tx.disstree_get_rules(tree) == r_texts("disstree_date_labels", "rules")


def test_date_time_labels_match_r():
    tree = _tree(["2020-01-05 10:30:00"] * 3 + ["2021-03-01 08:00:00"] * 3)
    labels = sorted(set(tx.disstreeleaf(tree, label=True).tolist()))
    assert labels == r_texts("disstree_date_labels", "datetime_labels")
