"""A length-1 kweights is recycled over the sequence length (TX-INT-20261122-015).

R recycles any length-1 ``kweights`` (``seqdist.R:265-268``); traminex recycled only a
0-d scalar, so ``[0.5]`` or ``np.array([0.5])`` became one weight followed by zeros and
two distinct sequences were at distance 0. Expected value: R's ``seqdist(method="NMS",
kweights=0.5)`` from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_matrix

from traminex import seqdef, seqdist


@pytest.mark.parametrize("kweights", [0.5, [0.5], np.array([0.5]), (0.5,), np.array([[0.5]])[0]])
@pytest.mark.parametrize("method", ["NMS"])
def test_length_one_kweights_is_recycled_as_r(kweights, method):
    x = seqdef([list("AABB"), list("ABAB")])
    np.testing.assert_allclose(
        seqdist(x, method, kweights=kweights), r_matrix("nms_kweights_length1"), rtol=0, atol=1e-12
    )


@pytest.mark.parametrize("method", ["NMS", "NMSMST", "SVRspell"])
def test_length_one_vector_equals_the_scalar_for_every_subsequence_method(method):
    x = seqdef([list("AABBC"), list("ABABC"), list("CCBAA")])
    np.testing.assert_array_equal(
        seqdist(x, method, kweights=[0.7]), seqdist(x, method, kweights=0.7)
    )


def test_control_a_longer_vector_is_still_zero_padded():
    x = seqdef([list("AABB"), list("ABAB")])
    padded = seqdist(x, "NMS", kweights=[1.0, 0.0, 0.0, 0.0])
    explicit = seqdist(x, "NMS", kweights=[1.0, 0.0])
    np.testing.assert_array_equal(padded, explicit)
