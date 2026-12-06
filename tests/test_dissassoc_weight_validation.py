"""dissassoc checks its weights at entry (TX-INT-20261122-036, -037).

- 036: with a missing group value, the weights were cut to the kept cases before their
  length was checked, so 11 weights for 8 cases were truncated (n total 28) and 5 weights
  raised a bare IndexError; without a missing value both are refused.
- 037: a negative weight reached NumPy's repeat on the replicate path ("repeats may not
  contain negative values."). Only the replicate paths refuse such weights: with
  ``weight_permutation="diss"`` R computes negative group totals (TX-AUD-20261010-079).

R refuses all of these too, with messages about its internals ("invalid 'times' argument",
"missing value where TRUE/FALSE needed"; probes/F/p036_037.R.out); traminex names the
problem.
"""

from __future__ import annotations

import numpy as np
import pytest

import traminex as tx

rng = np.random.default_rng(1)
_POINTS = rng.normal(size=(8, 2))
_D = np.sqrt(((_POINTS[:, None, :] - _POINTS[None, :, :]) ** 2).sum(axis=2))
_GROUP = np.array(["a", "b", "a", "b", None, "a", "b", "a"], dtype=object)


@pytest.mark.parametrize("length", [11, 5])
def test_weight_length_is_checked_before_missing_groups_are_dropped(length):
    with pytest.raises(ValueError, match="weights must have one value per observation"):
        tx.dissassoc(_D, _GROUP, weights=np.ones(length), R=1, weight_permutation="diss")


@pytest.mark.parametrize("bad", [-1.0, np.nan, np.inf])
@pytest.mark.parametrize("permutation", ["replicate", "rounded-replicate"])
def test_negative_or_non_finite_weights_are_refused_by_name(bad, permutation):
    weights = np.array([bad, 1, 1, 1], dtype=float)
    with pytest.raises(ValueError, match="weights must be finite and non-negative"):
        tx.dissassoc(
            _D[:4, :4], ["a", "b", "a", "b"], weights=weights, R=1, weight_permutation=permutation
        )


def test_valid_weights_with_a_missing_group_still_work():
    weighted = tx.dissassoc(_D, _GROUP, weights=np.ones(8), R=1, weight_permutation="diss")
    unweighted = tx.dissassoc(_D, _GROUP, R=1)
    assert np.isclose(weighted.stat.loc["Pseudo R2", "t0"], unweighted.stat.loc["Pseudo R2", "t0"])
