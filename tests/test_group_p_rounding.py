"""group_p's percentage labels follow R's arithmetic and rounding (TX-INT-20261122-074).

R computes ``round(100 * prop.table(xtabs(weights ~ group)), 1)``: the proportion first,
then the product, rounded by R's ``round`` (nmath/fround.c). traminex computed
``100 * counts / total`` and rounded with NumPy, so 23 "a" among 80 gave "a (28.8%)" where R
gives "a (28.7%)"; the reviewer counted 534 of 7,512 labels that differed. Expected values:
R's labels from ``make_goldens_integrated_audit_fixes.R`` (1,277 two-group cases and a
weighted one).
"""

from __future__ import annotations

import pytest
from r_goldens_integrated_audit import r_texts

import traminex as tx


@pytest.mark.parametrize("total", [80, 200, 1000])
def test_every_two_group_split_matches_r(total):
    expected = r_texts(f"group_p_sweep_{total}", "levels")
    labels: list[str] = []
    for k in range(1, total):
        labels.extend(tx.group_p(["a"] * k + ["b"] * (total - k)).categories)
    mismatched = [
        (index // 2 + 1, ours, r)
        for index, (ours, r) in enumerate(zip(labels, expected))
        if ours != r
    ]
    assert len(labels) == len(expected) and mismatched == []


def test_the_audit_trigger():
    r_labels = r_texts("group_p_sweep_80", "levels")[2 * 22 : 2 * 22 + 2]  # k = 23
    assert r_labels[0] == "a (28.7%)"  # the audit's reading of R
    assert list(tx.group_p(["a"] * 23 + ["b"] * 57).categories) == r_labels


def test_weighted_levels_match_r():
    result = tx.group_p(["x", "y", "x", "z"], weights=[0.1, 0.2, 0.3, 0.6])
    assert list(result.categories) == r_texts("group_p_weighted", "levels")


def test_extreme_group_percentages_keep_finite_totals_and_signed_cancellation():
    groups = ["a", "a", "b"]
    large = 1e308
    assert list(tx.group_p(groups, [large, large, large])) == [
        "a (66.7%)",
        "a (66.7%)",
        "b (33.3%)",
    ]
    assert list(tx.group_p(["a", "a", "a", "b"], [large, 1.0, -large, 1.0]).categories) == [
        "a (50%)",
        "b (50%)",
    ]
    assert list(tx.group_p(["a", "b"], [large, -large]).categories) == ["a (Inf%)", "b (-Inf%)"]
