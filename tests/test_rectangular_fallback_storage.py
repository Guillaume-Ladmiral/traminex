"""Fallback cross-set routes do not retain the stacked square (TX-INT-20261122-004).

The 2026-11-17 repair computes a true rectangle for OM (scalar indel, scalar or static
costs), LCS and explicit-cost DHD. The November 27 repair also covers explicit-cost HAM. Every other route stacks A and B, evaluates the cross
pairs in a square matrix and returned a view of its cross block, so a 300 x 2 result kept
a 302 x 302 array alive (729,632 bytes for 4,800). The block is now copied, so the square
is released; the values are the full matrix's cross block (the cross pairs computed by
the square route are the reference).
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

from traminex.distances import pairwise, pairwise_between_sets

K, L = 3, 6
I = np.ones((K, K)) - np.eye(K)
ROUTES = [
    ("OM", {"indel": np.ones(K), "subm": 2.0}),
    ("OM", {"indel": 1.0, "subm_by_pos": np.repeat(I[None], L, 0)}),
    ("LCP", {}),
    ("OMspell", {"indel": 1.0, "subm": 2.0, "expcost": 0.5}),
    ("TWED", {"subm": 2.0, "nu": 0.5, "h": 0.5}),
    ("NMS", {}),
    ("DUR", {}),
    ("JSD_TRANS", {}),
]


def _root(array):
    while isinstance(getattr(array, "base", None), np.ndarray):
        array = array.base
    return array


@pytest.mark.parametrize("deduplicate", [False, True])
@pytest.mark.parametrize(
    "method,options", ROUTES, ids=[f"{m}-{i}" for i, (m, _) in enumerate(ROUTES)]
)
def test_fallback_cross_block_owns_rectangular_storage(method, options, deduplicate):
    rng = np.random.default_rng(7)
    a = rng.integers(0, K, (30, L))
    b = np.vstack([rng.integers(0, K, (1, L)), a[[3]]])  # B repeats a row of A
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = pairwise_between_sets(a, b, method=method, deduplicate=deduplicate, **options)
        full = pairwise(np.vstack([a, b]), method=method, **options)
    assert result.shape == (30, 2)
    assert _root(result).nbytes <= result.nbytes
    np.testing.assert_allclose(result, full[:30, 30:], rtol=0, atol=1e-12)


@pytest.mark.parametrize("dense", [True, False], ids=["dense-WHAM", "ragged-LCS"])
def test_fallback_deduplication_only_evaluates_unique_cross_pairs(monkeypatch, dense):
    from traminex.distances import python_kernels as kernels

    rng = np.random.default_rng(332)
    a = rng.integers(0, 4, (120, 11))
    b = rng.integers(0, 4, (3, 11))
    if not dense:
        a = [row[: 11 - i % 2] for i, row in enumerate(a)]
        b = [row[: 11 - i % 2] for i, row in enumerate(b)]
    a[:60] = [a[0]] * 60
    b[1] = b[0]
    method = "WHAM" if dense else "LCS"
    expected = pairwise_between_sets(a, b, method=method)
    batches = []
    blocks = kernels._pair_blocks

    def count_blocks(*args, **kwargs):
        for left, right, write in blocks(*args, **kwargs):
            batches.append(len(left))
            yield left, right, write

    monkeypatch.setattr(kernels, "_pair_blocks", count_blocks)
    result = pairwise_between_sets(a, b, method=method, deduplicate=True)
    np.testing.assert_array_equal(result, expected)
    assert sum(batches) == 61 * 2


@pytest.mark.filterwarnings("ignore:Non-symmetric substitution cost matrix!")
@pytest.mark.parametrize("ragged", [False, True])
def test_fallback_preserves_direction_with_shared_unique_rows(ragged):
    # Per-state indels select the fallback in both forms. In the rectangle
    # the same two states occur both as a->b and b->a comparisons.
    a = [np.array([0]), np.array([1]), np.array([0])]
    b = [np.array([1]), np.array([0]), np.array([1])]
    expected = [[2.0, 0.0, 2.0], [0.0, 3.0, 0.0], [2.0, 0.0, 2.0]]
    if ragged:
        a.append(np.array([1, 1]))
        expected.append([10.0, 13.0, 10.0])
    d = pairwise_between_sets(
        a, b, method="OM", deduplicate=True, indel=[10.0, 10.0], subm=[[0.0, 2.0], [3.0, 0.0]]
    )
    np.testing.assert_array_equal(d, expected)
