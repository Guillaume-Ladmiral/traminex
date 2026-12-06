"""Whole-number arguments of seqgranularity, seqgen and seqindic_dyn (TX-INT-20261122-050, -075).

R's numbers are doubles, so ``tspan = 2``, ``n = 3`` and ``wstep = 2`` are the same values as
2.0, 3.0 and 2.0 there; traminex raised "'float' object cannot be interpreted as an integer"
for the float spellings. They are now accepted, and a non-integral value is refused rather
than truncated (R's ``seqindic.dyn`` truncates ``wstep`` with ``as.integer``,
seqindic-dyn.R:24; recorded on its ledger row). ``seqgranularity``'s refusal of a ``tspan``
below 1 said "greater than 1" although 1 is accepted; it now says "at least 1".
"""

from __future__ import annotations

import numpy as np
import pytest

import traminex as tx

_S = tx.seqdef([list("AABBCC"), list("ABCABC")])


@pytest.mark.parametrize("tspan", [2.0, np.int64(2), np.float64(2.0)])
def test_seqgranularity_takes_an_integral_tspan(tspan):
    expected = tx.seqgranularity(_S, tspan=2).to_strings()
    assert tx.seqgranularity(_S, tspan=tspan).to_strings() == expected


def test_seqgranularity_refuses_a_fractional_or_small_tspan():
    with pytest.raises(ValueError, match="tspan must be a whole number"):
        tx.seqgranularity(_S, tspan=2.5)
    with pytest.raises(ValueError, match="tspan must be at least 1"):
        tx.seqgranularity(_S, tspan=0)
    with pytest.raises(TypeError, match="tspan must be a whole number"):
        tx.seqgranularity(_S, tspan=True)


@pytest.mark.parametrize("n,length", [(3.0, 4), (3, 4.0), (np.int64(3), np.float64(4.0))])
def test_seqgen_takes_integral_counts(n, length):
    drawn = np.asarray(tx.seqgen(n, length, ["A", "B"], seed=1))
    assert drawn.shape == (3, 4)
    assert drawn.tolist() == np.asarray(tx.seqgen(3, 4, ["A", "B"], seed=1)).tolist()


@pytest.mark.parametrize("n,length,name", [(2.5, 4, "n"), (3, 4.5, "length")])
def test_seqgen_refuses_fractional_counts(n, length, name):
    with pytest.raises(ValueError, match=f"{name} must be a whole number"):
        tx.seqgen(n, length, ["A", "B"])


def test_seqindic_dyn_takes_an_integral_wstep():
    expected = tx.seqindic_dyn(_S, indic="entr", wstep=2)
    result = tx.seqindic_dyn(_S, indic="entr", wstep=2.0)
    np.testing.assert_array_equal(np.asarray(result), np.asarray(expected))


def test_seqindic_dyn_refuses_a_fractional_wstep():
    with pytest.raises(ValueError, match="wstep must be a whole number"):
        tx.seqindic_dyn(_S, indic="entr", wstep=2.5)
