"""stable_sorted_unique runs in linear time (TX-INT-20261122-061).

It collected distinct values with ``value not in list``, so n distinct values cost
O(n**2) comparisons (4,000 values 0.15 s, 16,000 values 1.79 s in the reviewer's timing);
event labels and person IDs reach it. The distinct values, their order and the equality
rules (True merges with 1, missing values are dropped) are unchanged.
"""

from __future__ import annotations

import time

import numpy as np

from traminex._categorical_order import stable_sorted_unique


def test_result_is_unchanged_for_mixed_and_missing_values():
    assert stable_sorted_unique([3, 1, 2, 1, None, 3.0, np.nan, 2]) == [1, 2, 3]
    assert stable_sorted_unique(["b", "a", "b", None, "c"]) == ["a", "b", "c"]


def test_many_distinct_values_take_linear_time():
    small, large = list(range(4000)), list(range(64000))
    started = time.perf_counter()
    assert stable_sorted_unique(small) == small
    small_time = time.perf_counter() - started
    started = time.perf_counter()
    assert stable_sorted_unique(large) == large
    large_time = time.perf_counter() - started
    # 16 times the values: quadratic work would take about 256 times as long.
    assert large_time < 80 * max(small_time, 1e-3)
