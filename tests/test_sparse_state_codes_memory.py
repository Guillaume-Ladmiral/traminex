"""DUR and JSD_TRANS size their work by the observed states, not the largest code
(reviewer item G4A-05).

Both built arrays of ``max(code) + 1`` entries (``K x K`` for JSD_TRANS) for every pair, so
the low-level ``pairwise`` on sparse codes (any code up to 2**31 - 1 is accepted) used
memory and time in proportion to the largest code: codes {0, 7, 3000} took 1.6 s for 15
pairs and about 1.5 GB in the reviewer's run. The distances depend only on the shares of the
observed states, so the codes are compacted first; results are unchanged (the reference is
the same data with dense codes).
"""

from __future__ import annotations

import tracemalloc

import numpy as np
import pytest

from traminex.distances import pairwise

BASE = np.random.default_rng(3).integers(0, 3, size=(6, 8))


@pytest.mark.parametrize(
    "method,options,top",
    [
        ("DUR", {"metric": "l1"}, 5_000_000),
        ("DUR", {"metric": "chi2"}, 5_000_000),
        ("DUR", {"metric": "cos"}, 5_000_000),
        ("JSD_TRANS", {}, 2000),
    ],
)
def test_sparse_codes_give_the_dense_result_within_bounded_memory(method, options, top):
    sparse = np.array([0, 7, top])[BASE]
    reference = pairwise(BASE, method=method, **options)
    pairwise(sparse, method=method, **options)  # warm any compilation first
    tracemalloc.start()
    result = pairwise(sparse, method=method, **options)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    np.testing.assert_array_equal(result, reference)
    assert peak < 2_000_000  # one vector of 5,000,001 floats is 40 MB; a 2001 x 2001 array 32 MB
