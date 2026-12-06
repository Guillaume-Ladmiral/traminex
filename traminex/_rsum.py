"""R's ``sum()`` of doubles, for the modules that reproduce R's rounding.

Private helpers shared by :mod:`traminex.disstree`, :mod:`traminex.events._mining`,
:mod:`traminex.stats_basic` and :mod:`traminex.stats_utils`.
"""

from __future__ import annotations

import numpy as np


def r_sum(values) -> float:
    """R's ``sum()`` of doubles, in R's order and precision.

    R adds the values one at a time into a C ``long double`` and rounds the
    total to double once: in R 4.6.1 ``sum(c(1, 1e-16, 1e-16))`` (and
    ``rowSums``/``colSums`` of the same values) is 1.0000000000000002, where
    double arithmetic gives 1. ``np.cumsum`` with ``dtype=np.longdouble`` (the
    platform's C long double) adds in the same order and precision, so the
    result is R's where NumPy's ``longdouble`` is the 80-bit type R uses on
    x86-64; where it is plain double (e.g. Windows builds of NumPy) this is the
    sequential double sum. A matrix is read column by column, as R stores it.
    """
    flat = np.asarray(values, dtype=float).ravel(order="F")
    if flat.size == 0:
        return 0.0
    return float(np.cumsum(flat, dtype=np.longdouble)[-1])


def r_group_sums(groups, values, size: int) -> np.ndarray:
    """R's ``tapply(values, groups, sum)``: each group's :func:`r_sum` in data order.

    ``groups`` holds codes ``0 .. size - 1``; a code without values sums to 0. A
    one-value group is that value; longer groups are summed one value at a time in
    a long double, as R does (TX-INT-20261122-073, -074).
    """
    codes = np.asarray(groups, dtype=np.int64)
    numbers = np.asarray(values, dtype=float)
    order = np.argsort(codes, kind="stable")
    ordered = numbers[order]
    bounds = np.searchsorted(codes[order], np.arange(size + 1))
    sums = np.zeros(size, dtype=float)
    for group, (lo, hi) in enumerate(zip(bounds[:-1], bounds[1:])):
        if hi - lo == 1:
            sums[group] = ordered[lo]
        elif hi > lo:
            sums[group] = float(np.cumsum(ordered[lo:hi], dtype=np.longdouble)[-1])
    return sums


def r_mean(values) -> float:
    """R's ``mean()`` of doubles: a long-double mean refined by a second pass.

    R (summary.c) sums into a long double, divides by n, then adds the mean of the
    residuals x[i] - s, also in long double, when the first mean is finite.
    """
    flat = np.asarray(values, dtype=float).ravel(order="F")
    if flat.size == 0:
        return float("nan")
    first = np.cumsum(flat, dtype=np.longdouble)[-1] / flat.size
    if not np.isfinite(float(first)):
        return float(first)
    correction = np.cumsum(flat.astype(np.longdouble) - first, dtype=np.longdouble)[-1]
    return float(first + correction / flat.size)
