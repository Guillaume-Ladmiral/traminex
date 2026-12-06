"""A cross block must allocate and evaluate only the requested dense pairs."""

from __future__ import annotations

import numpy as np
import pytest

import traminex.distances as distances
from traminex.distances import python_kernels as kernels

MATRIX = np.array([[0.0, 0.3, 0.7], [0.3, 0.0, 0.9], [0.7, 0.9, 0.0]])
ASYMMETRIC = np.array([[0.0, 0.3, 0.7], [0.8, 0.0, 0.9], [0.2, 0.6, 0.0]])
ROUTES = [
    ("OM", {"subm": 1.3, "indel": 0.6}),
    ("OM", {"subm": MATRIX, "indel": 0.6}),
    ("LCS", {}),
    ("DHD", {"subm": MATRIX}),
    ("HAM", {"subm": MATRIX}),
]


@pytest.mark.parametrize("method,options", ROUTES)
@pytest.mark.parametrize("shape", [(31, 2), (8, 13), (0, 3), (3, 0), (0, 0)])
@pytest.mark.parametrize("deduplicate", [False, True])
def test_rectangular_result_has_no_square_backing_and_matches_independent_pairs(
    method, options, shape, deduplicate
):
    n, m = shape
    x = np.random.default_rng(231).integers(0, 3, size=(n + m, 7), dtype=np.int32)
    a, b = x[:n], x[n:]
    result = distances.pairwise_between_sets(
        a, b, method=method, deduplicate=deduplicate, **options
    )
    assert result.shape == (n, m)
    backing = result
    while isinstance(backing.base, np.ndarray):
        backing = backing.base
    assert backing.nbytes <= n * m * np.dtype(float).itemsize
    expected = np.empty((n, m))
    for i in range(n):
        for j in range(m):
            if method == "OM":
                expected[i, j] = kernels.om_distance(a[i], b[j], **options)
            elif method == "LCS":
                expected[i, j] = 14 - 2 * distances.seqLLCS(a[i], b[j])
            else:
                expected[i, j] = options["subm"][a[i], b[j]].sum()
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("method,options", ROUTES)
def test_supported_cross_routes_never_call_the_square_dispatcher(monkeypatch, method, options):
    x = np.array([[0, 1, 2], [2, 0, 1], [1, 1, 0]], dtype=np.int32)

    def square_is_forbidden(*args, **kwargs):
        pytest.fail("a rectangular call entered the square dispatcher")

    monkeypatch.setattr(distances, "pairwise", square_is_forbidden)
    result = distances.pairwise_between_sets(x, x[[2, 0]], method=method, **options)
    assert result.shape == (3, 2)


@pytest.mark.filterwarnings("ignore:Non-symmetric substitution cost matrix!")
@pytest.mark.parametrize("method", ["OM", "DHD", "HAM"])
@pytest.mark.parametrize("deduplicate", [False, True])
def test_direction_with_duplicates_reordered_and_repeated_references(method, deduplicate):
    a = np.array([[0, 0], [1, 1], [0, 0], [2, 2]], dtype=np.int32)
    b = a[[3, 0, 1, 3]]
    options = {"subm": ASYMMETRIC}
    if method == "OM":
        options["indel"] = 2.0
    result = distances.pairwise_between_sets(
        a, b, method=method, deduplicate=deduplicate, **options
    )
    expected = (
        np.array([[0.7, 0, 0.3, 0.7], [0.9, 0.8, 0, 0.9], [0.7, 0, 0.3, 0.7], [0, 0.2, 0.6, 0]]) * 2
    )
    np.testing.assert_array_equal(result, expected)


@pytest.mark.parametrize("method,options", ROUTES)
def test_repeated_reference_positions_and_normalization_preserve_scale(method, options):
    x = np.array([[0, 1, 2], [2, 0, 1], [1, 1, 0], [2, 2, 0]], dtype=np.int32)
    left, right = [3, 0, 3], [2, 1, 2]
    norm = "maxlength" if method == "DHD" else "length"
    actual = distances.pairwise(x, method=method, ref_sets=(left, right), norm=norm, **options)
    full = distances.pairwise(x, method=method, norm=norm, **options)
    np.testing.assert_array_equal(actual, full[np.ix_(left, right)])


@pytest.mark.parametrize("method,options", ROUTES)
def test_zero_width_and_noncontiguous_inputs(method, options):
    x = np.random.default_rng(12).integers(0, 3, size=(7, 12), dtype=np.int64)[:, ::2]
    assert not x.flags.c_contiguous
    actual = distances.pairwise_between_sets(x, x[::-2], method=method, **options)
    expected = distances.pairwise(np.vstack([x, x[::-2]]), method=method, **options)[:7, 7:]
    np.testing.assert_array_equal(actual, expected)
    empty = distances.pairwise_between_sets(
        np.empty((2, 0), dtype=int), np.empty((3, 0), dtype=int), method=method, **options
    )
    np.testing.assert_array_equal(empty, np.zeros((2, 3)))


@pytest.mark.parametrize("method", ["OM", "LCS"])
def test_void_and_unequal_width_fallback_keeps_pair_values(method):
    a = np.array([[0, 1, 9], [1, 9, 9]])
    b = [np.array([1, 0]), np.array([], dtype=int)]
    result = distances.pairwise_between_sets(a, b, method=method, void=9)
    np.testing.assert_array_equal(result, [[2, 2], [1, 1]])


@pytest.mark.parametrize(
    "bad",
    [np.array([[0.0, 1.0]]), np.array([[True, False]]), np.array([[0, 2**32]], dtype=np.uint64)],
)
def test_cross_route_still_validates_original_code_dtype_and_range(bad):
    with pytest.raises((TypeError, ValueError), match="integer|32-bit"):
        distances.pairwise_between_sets(bad, np.array([[0, 1]]))
