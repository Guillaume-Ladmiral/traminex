"""seqistatd and seqstatd map cells to states in one array lookup (reviewer item G6-07).

Both functions said "Vectorised: one np.bincount call" but first mapped every cell to its
column through a Python dictionary, one call per cell (the reviewer timed seqistatd at
1.9 s for 20,000 x 50; 0.29 to 0.76 s here before the change, about 0.035 s after, on a
loaded host). The mapping is now one lookup array; results are unchanged, including
external marker codes and void.
"""

from __future__ import annotations

import time
import warnings

import numpy as np

import traminex as tx
from traminex.sequences import STSList


def _object(rows=20000, width=50):
    rng = np.random.default_rng(1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        return tx.seqdef(rng.choice(list("ABCD"), size=(rows, width)))


def _best_of(call, repeats=3):
    call()
    best = float("inf")
    for _ in range(repeats):
        started = time.perf_counter()
        call()
        best = min(best, time.perf_counter() - started)
    return best


def test_counts_with_external_markers_and_void_are_unchanged():
    x = STSList(
        data=np.array([[0, 1, 3, 4], [1, 1, 4, 4], [3, 0, 1, 4]]),
        alphabet=["A", "B"],
        nr="*",
        void="%",
        nr_code=3,
        void_code=4,
    )
    canonical = x._canonicalized()
    decoded = [[x._state_for_code(int(code)) for code in row] for row in x.data]
    for include_missing in (False, True):
        counted = {"A", "B", "*"} if include_missing else {"A", "B"}
        expected = [
            [row.count(state) if state in counted else 0 for state in canonical.alphabet]
            for row in decoded
        ]
        assert tx.seqistatd(x, include_missing=include_missing).tolist() == expected
    # seqstatd's values are pinned against R elsewhere (tests/test_r_goldens_*seqstatd*); here
    # both marker representations must give the same frequencies.
    np.testing.assert_array_equal(
        np.asarray(tx.seqstatd(x)["Frequencies"], dtype=float),
        np.asarray(tx.seqstatd(canonical)["Frequencies"], dtype=float),
    )


def test_twenty_thousand_sequences_take_a_fraction_of_a_second():
    x = _object()
    assert _best_of(lambda: tx.seqistatd(x)) < 0.15
    assert _best_of(lambda: tx.seqstatd(x)) < 0.15
