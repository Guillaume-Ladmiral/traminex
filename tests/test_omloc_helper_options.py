"""The public omloc helper refuses the keys it sets and takes a full-alphabet matrix
(TX-INT-20261122-063).

``omloc`` computes ``method``, ``indel``, ``indel_by_pos``, ``subm`` and ``subm_by_pos``
itself and forwards the other keywords to ``pairwise``; passing one of those five failed
inside ``pairwise`` ("got multiple values for keyword argument 'indel'"), which named
neither the wrapper nor its own options. They are now refused by name, pointing to
``indel_base``/``indel_method``/``subm_base``. A ``subm_base`` matrix with a row per state
of an alphabet larger than the observed codes was refused although its unobserved rows are
never read; it is accepted, and the result equals that of its observed block.
"""

from __future__ import annotations

import numpy as np
import pytest

from traminex.distances.omloc import omloc

SEQ = np.array([[0, 1, 1, 2], [1, 0, 2, 2], [2, 2, 1, 0]])


@pytest.mark.parametrize(
    "key,value",
    [
        ("indel", 2.0),
        ("subm", 3.0),
        ("method", "OM"),
        ("indel_by_pos", [1.0] * 5),
        ("subm_by_pos", None),
    ],
)
def test_keys_the_wrapper_sets_are_refused_by_name(key, value):
    with pytest.raises(TypeError, match=rf"omloc sets '{key}' itself"):
        omloc(SEQ, **{key: value})


@pytest.mark.parametrize("timevarying", [False, True])
def test_a_matrix_for_a_larger_alphabet_is_accepted(timevarying):
    full = np.array([[0, 1, 2, 3], [1, 0, 1, 2], [2, 1, 0, 1], [3, 2, 1, 0]], dtype=float)
    observed = full[:3, :3]
    result = omloc(SEQ, subm_base=full, subm_timevarying=timevarying)
    expected = omloc(SEQ, subm_base=observed, subm_timevarying=timevarying)
    np.testing.assert_array_equal(result, expected)


def test_control_forwarded_options_still_reach_pairwise():
    square = omloc(SEQ)
    condensed = omloc(SEQ, condensed=True)
    np.testing.assert_array_equal(condensed, square[np.triu_indices(3, 1)])
