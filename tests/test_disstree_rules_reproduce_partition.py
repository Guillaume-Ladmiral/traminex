"""disstree rules reproduce the fitted partition (TX-INT-20261122-008).

R prints a numeric threshold with ``format(breaks, digits = 5)`` (disstree.R:63-70), and
its ``breaks`` is the 15-digit text of the left level read back. For values 1/3 and 2/3
the rules read ``x <= 0.33333`` and ``disstree.assign`` puts all 12 cases in one leaf
although the tree has two (live R: the generator rows below). traminex copied this. The
rules now keep R's text when it separates the two groups and otherwise use the fewest
digits of the largest left value that do; leaf labels keep R's 5-digit display. Recorded as
a correction of R.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from r_goldens_integrated_audit import r_numbers, r_texts

import traminex as tx


def _thirds():
    x = np.tile([1 / 3, 2 / 3], 6)
    D = np.abs(x[:, None] - x[None]) * 3 + 0.01 * (1 - np.eye(12))
    return tx.disstree(D, pd.DataFrame({"x": x}), R=1, min_size=0.1, max_depth=2), x


def test_r_rules_misassign_the_thirds():
    assert r_texts("disstree_rules_break_digits", "rules") == ["x <= 0.33333", "x > 0.33333"]
    assert set(r_numbers("disstree_rules_break_digits", "assign").tolist()) == {2.0}
    assert len(set(r_numbers("disstree_rules_break_digits", "leaves").tolist())) == 2


def test_rules_reproduce_the_fitted_leaves():
    tree, x = _thirds()
    leaves = tx.disstreeleaf(tree)
    assert leaves.tolist() == r_numbers("disstree_rules_break_digits", "leaves").tolist()
    rules = tx.disstree_get_rules(tree)
    # disstree_assign gives each case the position of its rule, as R's does; the rules
    # reproduce the tree when the two partitions coincide.
    assigned = np.asarray(tx.disstree_assign(rules, pd.DataFrame({"x": x})), dtype=int)
    pairs = set(zip(assigned.tolist(), leaves.tolist()))
    assert len(pairs) == len(set(leaves.tolist())) == len(set(assigned.tolist())) == 2
    assert rules == ["x <= 0.3333333333333333", "x > 0.3333333333333333"]


def test_labels_keep_r_display():
    tree, _ = _thirds()
    assert set(tx.disstreeleaf(tree, label=True).tolist()) == {"x <= 0.33333", "x > 0.33333"}


def test_a_split_with_only_missing_values_on_one_side():
    # Every observed value goes left and only the missing values right: the right side has
    # no observed value to bound the threshold. The repair above raised "zero-size array"
    # here (TX-FIX-20261122-040); R's tree and rules are kept.
    position = np.array([0, 0.1, 0.2, 0.3, 0.4, 0.5, 10, 10.1])
    D = np.abs(position[:, None] - position[None])
    x = pd.DataFrame({"x": [1, 2, 3, 4, 5, 6, np.nan, np.nan]})
    tree = tx.disstree(D, x, R=1, min_size=0.125)
    assert (
        tx.disstreeleaf(tree).tolist()
        == r_numbers("disstree_rules_missing_side", "leaves").tolist()
    )
    assert tx.disstree_get_rules(tree) == r_texts("disstree_rules_missing_side", "rules")


def test_a_break_r_prints_correctly_keeps_r_text():
    x = np.repeat([1.0, 2.5, 4.0], 4)
    D = np.abs(x[:, None] - x[None]) + 0.01 * (1 - np.eye(12))
    tree = tx.disstree(D, pd.DataFrame({"x": x}), R=1, min_size=0.1, max_depth=2)
    rules = tx.disstree_get_rules(tree)
    labels = sorted(set(tx.disstreeleaf(tree, label=True).tolist()))
    assert sorted(rules) == labels
