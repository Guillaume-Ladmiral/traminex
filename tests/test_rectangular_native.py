"""Private rectangular pybind11 boundaries and actual accelerated dispatch."""

from __future__ import annotations

import numpy as np
import pytest

import traminex.distances as distances
from traminex.distances import _batched
from traminex.distances import python_kernels as kernels

pb = pytest.importorskip("traminex._pb_kernels", reason="compiled _pb_kernels not built")


@pytest.mark.parametrize("name", ["between_lcs", "between_om", "between_om_mat"])
@pytest.mark.parametrize("split", [0, 1, 4, 7])
def test_native_cross_kernel_has_rectangular_ownership_and_reference_bytes(name, split):
    x = np.random.default_rng(17).integers(0, 3, (7, 9), dtype=np.int64)[:, ::2]
    matrix = np.array([[0.0, 0.2, 0.7], [0.2, 0.0, 0.6], [0.7, 0.6, 0.0]])
    args = () if name == "between_lcs" else (0.4, matrix if name.endswith("mat") else 0.9)
    result = getattr(pb, name)(x, split, *args)
    assert result.shape == (split, len(x) - split)
    assert result.base is None
    expected = np.empty(result.shape)
    for i in range(split):
        for j in range(len(x) - split):
            expected[i, j] = (
                kernels.lcs_distance(x[i], x[split + j])
                if name == "between_lcs"
                else kernels.om_distance(x[i], x[split + j], *args)
            )
    assert result.tobytes() == expected.tobytes()


@pytest.mark.parametrize("split", [-1, 4])
def test_native_split_bounds_are_checked_before_pointer_arithmetic(split):
    x = np.array([[0, 1], [1, 0], [0, 0]], dtype=np.int32)
    for name, args in (
        ("between_lcs", ()),
        ("between_om", (1.0, 2.0)),
        ("between_om_mat", (1.0, np.array([[0.0, 2.0], [2.0, 0.0]]))),
    ):
        with pytest.raises(ValueError, match="left_count"):
            getattr(pb, name)(x, split, *args)


@pytest.mark.parametrize(
    "bad",
    [np.array([[0.0, 1.0]]), np.array([[False, True]]), np.array([[0, 2**32]], dtype=np.uint64)],
)
def test_native_original_dtype_and_range_are_checked(bad):
    with pytest.raises((TypeError, ValueError), match="integer|32-bit"):
        pb.between_lcs(bad, 1)


def test_native_matrix_validates_cross_set_costs_and_state_bounds():
    x = np.array([[0], [1]], dtype=np.int32)
    with pytest.raises(ValueError, match="state codes"):
        pb.between_om_mat(x, 1, 1.0, np.zeros((1, 1)))
    with pytest.raises(ValueError, match="finite"):
        pb.between_om_mat(x, 1, 1.0, np.array([[0.0, np.nan], [1.0, 0.0]]))


def test_public_native_cross_dispatch_cannot_silently_use_numba_or_batched_python(monkeypatch):
    if distances._impl_name() != "pybind11":
        pytest.skip("active backend is not the compiled kernel")

    def forbidden(*args, **kwargs):
        pytest.fail("the native cross dispatcher used the portable kernel")

    monkeypatch.setattr(kernels, "_HAVE_NUMBA", False)
    monkeypatch.setattr(_batched, "om_raw", forbidden)
    monkeypatch.setattr(_batched, "lcs_raw", forbidden)
    x = np.array([[0, 0], [1, 1], [0, 1]], dtype=np.int32)
    for method in ("OM", "LCS"):
        result = distances.pairwise_between_sets(x, x[[1]], method=method)
        np.testing.assert_array_equal(result, [[4.0], [0.0], [2.0]])
