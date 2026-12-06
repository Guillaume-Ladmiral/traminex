"""Adding a marker code never overflows narrow integer storage (TX-INT-20261122-005).

``STSList`` accepts any integral dtype and keeps it. Where traminex adds a code the
caller's dtype cannot hold (an external marker folded into the alphabet, a marker
``seqgen_missing`` inserts, the phantom missing state an equivalence class selects),
it must widen the storage of its own copy: the code must be representable. NumPy
raised ``OverflowError: Python integer 128 out of bounds for int8``.
"""

from __future__ import annotations

import numpy as np
import pytest

import traminex as tx
from traminex.sequences import STSList


def _states(count: int) -> list[str]:
    return [f"S{index}" for index in range(count)]


@pytest.mark.parametrize("dtype,count", [(np.int8, 128), (np.uint8, 256), (np.int16, 32768)])
def test_folding_an_external_marker_widens_narrow_storage(dtype, count):
    data = np.array([[0, 1], [count - 1, 0]], dtype=dtype)
    source = STSList(data, _states(count), nr_code=count)
    folded = source._canonicalized()
    assert folded.alphabet[count] == source.nr
    assert np.iinfo(folded.data.dtype).max >= count
    np.testing.assert_array_equal(folded.data, data.astype(np.int64))
    assert source.data.dtype == dtype  # the caller's object keeps its storage
    distribution = tx.seqstatd(source)
    assert distribution is not None


def test_folding_writes_the_marker_code_into_widened_storage():
    data = np.array([[0, 127], [127, 0]], dtype=np.int8)
    alphabet = _states(127)  # codes 0..126; 127 is the external void code
    source = STSList(data, alphabet, void_code=127)
    folded = source._canonicalized()
    assert folded.void_code == 127
    assert folded.to_strings() == source.to_strings()


@pytest.mark.parametrize("dtype,count", [(np.int8, 127), (np.uint8, 255)])
def test_seqgen_missing_adds_markers_beyond_narrow_storage(dtype, count):
    data = np.tile(np.arange(4, dtype=dtype), (6, 1))
    source = STSList(data, _states(count))
    result = tx.seqgen_missing(
        source, p_cases=1.0, p_left=0.5, p_gaps=0.5, p_right=0.5, mt_gaps="void", random_state=3
    )
    assert result.nr_code == count and result.void_code == count + 1
    assert np.any(result.data == result.nr_code)
    assert np.iinfo(result.data.dtype).max >= count + 1
    assert source.data.dtype == dtype


def test_control_wide_storage_is_unchanged():
    data = np.array([[0, 1], [1, 0]], dtype=np.int64)
    source = STSList(data, ["A", "B"], nr_code=2)
    assert source._canonicalized().data.dtype == np.int64


def test_a_phantom_missing_state_in_an_equivalence_class_widens_narrow_storage():
    # An equivalence class headed by the unobserved missing marker makes the ranked
    # rewrite add that state's code (128 here, beyond int8); storage width must not
    # change the result, so the int64 copy of the same data is the reference.
    states = [f"S{index:03d}" for index in range(128)]
    data = np.array([[0, 1, 2, 127], [1, 0, 2, 3]], dtype=np.int8)
    arguments = dict(state_order=states, state_equiv=[["*", "S000"]], with_missing=True)
    narrow = tx.seqidegrad(STSList(data, states), **arguments)
    wide = tx.seqidegrad(STSList(data.astype(np.int64), states), **arguments)
    np.testing.assert_array_equal(np.asarray(narrow, dtype=float), np.asarray(wide, dtype=float))
