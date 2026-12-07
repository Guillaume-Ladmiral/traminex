"""Pair-local dense cross distances with rectangular work and result storage.

Ragged/void, position-dependent OM and per-state indels retain the row engine.
Dataset-fitted configurations are resolved or refused by the public dispatcher.
"""

from __future__ import annotations

import numpy as np

from . import _batched
from . import python_kernels as kernels
from ._normalization import normalize_value, resolve_norm_code
from ._validation import BASE_ALLOWED_PAIRWISE_KWARGS, validate_pairwise_kwargs

if kernels._NUMBA_IMPORTED:
    from .python_kernels import njit, prange

    # Not cached (python_kernels._cached_njit): these kernels call kernels defined in
    # python_kernels.py, and Numba's cache does not notice a change to another file.

    @njit(parallel=True)
    def _om_scalar_between(a, b, indel, subm):
        out = np.empty((a.shape[0], b.shape[0]), dtype=np.float64)
        for i in prange(a.shape[0]):
            for j in range(b.shape[0]):
                out[i, j] = kernels._om_distance_scalar_nb(a[i], b[j], indel, subm)
        return out

    @njit(parallel=True)
    def _om_matrix_between(a, b, indel, subm):
        out = np.empty((a.shape[0], b.shape[0]), dtype=np.float64)
        for i in prange(a.shape[0]):
            for j in range(b.shape[0]):
                out[i, j] = kernels._om_distance_matrix_nb(a[i], b[j], indel, subm)
        return out

    @njit(parallel=True)
    def _lcs_between(a, b):
        out = np.empty((a.shape[0], b.shape[0]), dtype=np.float64)
        for i in prange(a.shape[0]):
            for j in range(b.shape[0]):
                out[i, j] = kernels._lcs_distance_nb(a[i], b[j])
        return out


def _unique_rows(matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    groups, first = kernels._stable_groups(matrix)
    inverse = np.empty(len(matrix), dtype=int)
    for index, members in enumerate(groups):
        inverse[members] = index
    return matrix[first], inverse


def _cross_blocks(n: int, m: int, width: int):
    """Row-major cross pairs, with bounded index and position-cost arrays."""
    size = min(kernels._PAIR_BLOCK, _batched.batch_size(width, depth=3))
    for start in range(0, n * m, size):
        positions = np.arange(start, min(start + size, n * m), dtype=np.int64)
        yield positions // m, positions % m


def _classic_raw(a: np.ndarray, b: np.ndarray, method: str, indel: float, subm):
    from . import _impl_name, _pb

    implementation = _impl_name()
    native_name = (
        "between_lcs"
        if method == "LCS"
        else ("between_om_mat" if isinstance(subm, np.ndarray) else "between_om")
    )
    if implementation == "pybind11" and _pb is not None and hasattr(_pb, native_name):
        combined = np.vstack([a, b])
        function = getattr(_pb, native_name)
        return (
            function(combined, len(a))
            if method == "LCS"
            else function(combined, len(a), indel, subm)
        )
    if kernels._HAVE_NUMBA:
        if method == "LCS":
            return _lcs_between(a, b)
        function = _om_matrix_between if isinstance(subm, np.ndarray) else _om_scalar_between
        return function(a, b, indel, subm)

    # Reuse the maintained bounded batch DP when Numba/native are absent.
    # This preserves the accelerated portable route rather than running a
    # Python dynamic program for each of a large number of pairs.
    rows = list(a) + list(b)
    out = np.empty((len(a), len(b)), dtype=float)
    for left, right in _cross_blocks(len(a), len(b), a.shape[1]):
        values = (
            _batched.lcs_raw(rows, left, right + len(a))
            if method == "LCS"
            else _batched.om_raw(rows, left, right + len(a), indel=indel, subm=subm)
        )
        out[left, right] = values
    return out


def _fixed_raw(a: np.ndarray, b: np.ndarray, costs: np.ndarray) -> np.ndarray:
    out = np.empty((len(a), len(b)), dtype=float)
    for left, right in _cross_blocks(len(a), len(b), a.shape[1]):
        out[left, right] = kernels._fixed_position_sums(a, b, left, right, costs)
    return out


def _normalize_fixed(out: np.ndarray, maxdist: float, method: str, norm) -> np.ndarray:
    code = resolve_norm_code(method, norm)
    if code:
        for index in np.ndindex(out.shape):
            out[index] = normalize_value(float(out[index]), maxdist, maxdist, maxdist, code)
    return out


def dense_between(a, b, method: str, options: dict, *, deduplicate: bool) -> np.ndarray | None:
    """A dense rectangular result, or None for an explicitly unsupported route.

    Validation sees the complete A/B state inventory before deduplication.
    Both independent sets retain first-occurrence order, and every comparison
    reads A first, including when B repeats an A row or costs are asymmetric.
    """
    from . import _impl_name, _map_norm, _normalize_om_output

    m = method.upper()
    if m not in {"OM", "LCS", "DHD", "HAM"}:
        return None
    kw = dict(options)
    void = kw.pop("void", None)
    if void is not None and (np.any(a == void) or np.any(b == void)):
        return None
    allow_zero = bool(kw.pop("_allow_zero_indel", False))
    if m == "OM" and (
        np.ndim(kw.get("indel", 1.0)) != 0
        or kw.get("indel_by_pos") is not None
        or kw.get("subm_by_pos") is not None
    ):
        return None
    if set(kw) - BASE_ALLOWED_PAIRWISE_KWARGS[m]:
        return None
    if m in {"DHD", "HAM"} and kw.get("subm") is None:
        return None
    if m == "HAM" and kw.get("norm") not in (None, "none", "maxlength", "auto", "length", "max"):
        return None
    validate_pairwise_kwargs(m, kw, dispatcher=True)
    norm = _map_norm(m, kw.get("norm")) if m in {"OM", "LCS"} else kw.get("norm")
    combined = np.vstack([a, b])
    subm, indel = None, 1.0
    if m == "OM":
        indel = float(kw.get("indel", 1.0))
        if not np.isfinite(indel):
            return None
        if indel < 0 or (indel == 0 and not allow_zero):
            raise ValueError("OM indel cost must be strictly positive")
        subm = kw.get("subm", 2.0)
        subm = kernels._validate_substitution_costs(
            2.0 if subm is None else subm, seqmat=combined, method="OM", allow_scalar=True
        )
        if isinstance(subm, np.ndarray):
            kernels._warn_asymmetric_costs(subm, stacklevel=4)
    elif m == "HAM":
        subm = kernels._validate_substitution_costs(
            kw["subm"], seqmat=combined, method="HAM", allow_scalar=False
        )
        kernels._warn_asymmetric_costs(subm, stacklevel=4)
    elif m == "DHD":
        subm = kernels._validate_low_level_dhd_costs(
            kw["subm"],
            length=a.shape[1],
            observed_states=int(combined.max()) + 1 if combined.size else 0,
        )
        kernels._warn_asymmetric_costs(subm, stacklevel=4)
    _impl_name()  # A requested but unavailable backend still fails, including empty blocks.
    if deduplicate:
        a, inverse_a = _unique_rows(a)
        b, inverse_b = _unique_rows(b)
    if m in {"DHD", "HAM"}:
        assert isinstance(subm, np.ndarray)
        out = _fixed_raw(a, b, subm)
        if m == "DHD":
            out = _normalize_fixed(out, kernels._dhd_max_cost_sum(subm), m, norm)
        elif norm not in (None, "none"):
            bound = a.shape[1] * kernels._subm_max_all(subm)
            if bound > 0:
                out /= bound
    else:
        out = _classic_raw(a, b, m, indel, subm)
        if m == "OM":
            assert subm is not None
            out = _normalize_om_output(out, seqmat=a, subm=subm, indel=indel, norm=norm)
        elif norm == "length" and a.shape[1] > 0:
            out = out / float(2 * a.shape[1])
    return out[np.ix_(inverse_a, inverse_b)] if deduplicate else out
