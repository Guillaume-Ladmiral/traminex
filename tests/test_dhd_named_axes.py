"""Labelled DHD costs keep their seqcost axes even when K equals T."""

import warnings

import numpy as np
import pytest

import traminex as tx
from traminex.distances import pairwise, pairwise_between_sets
from traminex.distances.costs import SeqCostMatrix
from traminex.distances.python_kernels import CostDiagnosticMessage


@pytest.mark.parametrize("width", [3, 4])
def test_dhd_identifies_named_costs_before_numpy_conversion(width):
    x = tx.seqdef([list(s[:width]) for s in ("AAAA", "BCBB", "CCCC")], alphabet=list("ABC"))
    values = np.zeros((3, 3, width))
    for i, j, t, val in [(0, 1, 2, 2), (0, 2, 1, 5), (1, 2, 0, 3)]:
        values[i, j, t] = values[j, i, t] = val
    tagged = SeqCostMatrix(values, tuple("ABC"), tuple("ABC"), tuple(map(str, range(width))))
    moved = np.moveaxis(values, -1, 0)
    manual = np.array(
        [
            [sum(values[a, b, t] for t, (a, b) in enumerate(zip(u, v))) for v in x.data]
            for u in x.data
        ]
    )
    assert manual[0, 2] == 5
    with warnings.catch_warnings(record=True) as named:
        warnings.simplefilter("always", CostDiagnosticMessage)
        actual = tx.seqdist(x, "DHD", subm=tagged)
    with warnings.catch_warnings(record=True) as bare:
        warnings.simplefilter("always", CostDiagnosticMessage)
        control = tx.seqdist(x, "DHD", subm=moved)
    assert named and all(issubclass(m.category, CostDiagnosticMessage) for m in named)
    assert [str(m.message) for m in named] == [str(m.message) for m in bare]
    np.testing.assert_array_equal(actual, manual)
    np.testing.assert_array_equal(control, manual)
    if width == 3:
        with warnings.catch_warnings(record=True) as transposed:
            warnings.simplefilter("always", CostDiagnosticMessage)
            warnings.filterwarnings("always", message="Non-symmetric substitution cost matrix!")
            assert tx.seqdist(x, "DHD", subm=values)[0, 2] == 2
        assert any("Non-symmetric" in str(message.message) for message in transposed)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always", CostDiagnosticMessage)
        np.testing.assert_array_equal(tx.seqdist(x, "DHD", subm=tagged, refseq=3), manual[:, 2])
        np.testing.assert_array_equal(
            tx.seqdist(x, "DHD", subm=tagged, ref_sets=([0, 2], [1])), manual[[0, 2], 1:2]
        )
        np.testing.assert_array_equal(pairwise(x.data, "DHD", subm=tagged), manual)
        np.testing.assert_array_equal(
            pairwise_between_sets(x.data, x.data[:1], method="DHD", subm=tagged), manual[:, :1]
        )


def test_public_seqcost_time_varying_trate_can_feed_seqdist():
    x = tx.seqdef([list(s) for s in ("AABB", "ABAB", "BAAA")])
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always", CostDiagnosticMessage)
        sm = tx.seqcost(x, "TRATE", time_varying=True, cval=4)["sm"]
        np.testing.assert_allclose(
            tx.seqdist(x, "DHD", subm=sm), tx.seqdist(x, "DHD", subm="TRATE")
        )
