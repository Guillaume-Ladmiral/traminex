"""Explicit-cost DHD keeps per-pair NumPy sum bytes without Python pair loops."""

from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import pytest

import traminex.distances as distances
from traminex.distances import _batched
from traminex.distances import python_kernels as kernels


@pytest.mark.parametrize("width", [0, 1, 7, 8, 65, 70, 127, 128, 129, 257])
@pytest.mark.parametrize("time_varying", [False, True])
def test_explicit_cost_reductions_keep_the_reference_bytes(width, time_varying):
    rng = np.random.default_rng(341)
    x = rng.integers(0, 4, (7, width), dtype=np.int32)
    matrix = np.abs(np.subtract.outer([0.0, 0.1, 0.7, 1.3], [0.0, 0.1, 0.7, 1.3]))
    costs = matrix * np.linspace(0.1, 3.2, width)[:, None, None] if time_varying else matrix
    actual = distances.pairwise(x, method="DHD", subm=costs)
    expected = np.zeros((7, 7))
    for i in range(7):
        for j in range(i + 1, 7):
            values = costs[np.arange(width), x[i], x[j]] if time_varying else costs[x[i], x[j]]
            expected[i, j] = expected[j, i] = values.sum()
    assert actual.tobytes() == expected.tobytes()
    cross = distances.pairwise_between_sets(x, x[[3, 0, 3]], method="DHD", subm=costs)
    assert cross.tobytes() == expected[:, [3, 0, 3]].tobytes()


@pytest.mark.filterwarnings("ignore:Non-symmetric substitution cost matrix!")
@pytest.mark.parametrize("asymmetric", [False, True])
def test_explicit_square_route_uses_bounded_reductions_instead_of_pair_callbacks(
    monkeypatch, asymmetric
):
    x = np.random.default_rng(91).integers(0, 3, (11, 9), dtype=np.int32)
    costs = np.ones((3, 3)) - np.eye(3)
    if asymmetric:
        costs[1, 0] = 0.5
    expected = distances.pairwise(x, method="DHD", subm=costs)

    def forbidden(*args, **kwargs):
        pytest.fail("explicit costs entered the Python per-pair callback engine")

    monkeypatch.setattr(kernels, "_pairwise_apply", forbidden)
    monkeypatch.setattr(kernels, "_pairwise_apply_stable_unique", forbidden)
    monkeypatch.setattr(_batched, "_BATCH_CELLS", 120)
    original = kernels._fixed_position_sums
    batch_pairs = []

    def observed(a, b, left, right, matrix):
        batch_pairs.append(len(left))
        assert len(left) <= _batched.batch_size(9, depth=3)
        return original(a, b, left, right, matrix)

    monkeypatch.setattr(kernels, "_fixed_position_sums", observed)
    actual = distances.pairwise(x, method="DHD", subm=costs)
    assert actual.tobytes() == expected.tobytes()
    assert len(batch_pairs) > 1


@pytest.mark.parametrize("method", ["OM", "DHD"])
def test_costs_within_asymmetry_warning_tolerance_still_have_cross_set_direction(method):
    x = np.array([[0], [1]], dtype=np.int32)
    matrix = np.array([[0.0, 1.0], [1.0 + 5e-8, 0.0]])
    options = {"subm": matrix}
    if method == "OM":
        options["indel"] = 2.0
    result = distances.pairwise_between_sets(x, x[[0]], method=method, deduplicate=True, **options)
    # Direct pair cost, also R refseq=list(1:2, 1). Warning tolerance does not
    # turn the accepted cost matrix into a mathematically symmetric one.
    np.testing.assert_array_equal(result, [[0.0], [1.0 + 5e-8]])


@pytest.mark.parametrize("deduplicate", [False, True])
@pytest.mark.parametrize("norm", [None, "length"])
@pytest.mark.parametrize("route", ["ragged", "void", "state_indel", "position", "position_large"])
def test_fallback_cross_deduplication_preserves_every_cost_direction(route, norm, deduplicate):
    backward = 1.5 if route == "position_large" else 1.0 + 5e-8
    matrix = np.array([[0.0, 1.0], [backward, 0.0]])
    options = {"subm": matrix, "indel": 2.0}
    if route.startswith("position"):
        a = np.array([[0, 0], [1, 1]])
        b = a[[0]]
        options = {"subm_by_pos": np.repeat(matrix[None], 2, axis=0), "indel": 2.0}
        expected = 2 * backward
    elif route == "void":
        a = np.array([[0, 9], [1, 1]])
        b = a[[0]]
        options["void"] = 9
        expected = 2.0 + backward
    else:
        a = [np.array([0]), np.array([1, 1])]
        b = [np.array([0])]
        if route == "state_indel":
            options["indel"] = np.array([2.0, 2.0])
        expected = 2.0 + backward
    # The cheaper edit path substitutes each paired state and inserts the
    # unmatched state, when present. A full symmetric triangle cannot attest
    # this direction when B repeats the earlier A row.
    with (
        pytest.warns(UserWarning, match="Non-symmetric")
        if route == "position_large"
        else nullcontext()
    ):
        result = distances.pairwise_between_sets(
            a, b, method="OM", norm=norm, deduplicate=deduplicate, **options
        )
    np.testing.assert_array_equal(result, [[0.0], [expected / (2 if norm == "length" else 1)]])


def test_dhd_nonfinite_and_diagonal_refusals_do_not_change():
    x = np.array([[0, 1], [1, 0]], dtype=np.int32)
    for bad in (
        np.array([[0.0, np.inf], [np.inf, 0.0]]),
        np.ones((2, 2)),
        np.array([[0, -1], [-1, 0]]),
    ):
        with pytest.raises(ValueError, match="DHD"):
            distances.pairwise_between_sets(x, x[:1], method="DHD", subm=bad)


def test_overflow_sums_and_reference_masks_keep_the_existing_policy():
    x = np.array([[0, 0], [1, 1], [0, 1]], dtype=np.int32)
    costs = np.array([[0, np.finfo(float).max], [np.finfo(float).max, 0]])
    actual = distances.pairwise(x, method="DHD", subm=costs, ref_sets=([2, 0], [1, 0, 1]))
    maximum = np.finfo(float).max
    np.testing.assert_array_equal(actual, [[maximum, maximum, maximum], [np.inf, 0, np.inf]])
