"""Weighted dissassoc permutations that keep every group reproduce t0 exactly (TX-INT-20261122-007).

A permutation that maps each group onto itself gives the same groups, so its statistics
equal the observed ones and count under ``t >= t0``. R sorts each group's permuted member
indices before summing (``sort.int(ind[...])``, ``dissassocweighted.R:91, 119, 148``),
so those sums run in the observed order and reproduce t0 to the last bit. traminex summed
in permuted order, so some exact ties fell one unit in the last place below t0 (Bartlett:
47 of 53 ties at n = 8), biasing the p-values downward. The expected property comes from
the definition; R's source fixes the summation order.
"""

from __future__ import annotations

import numpy as np
import pytest

import traminex as tx


def _below_t0_ties(result):
    t = np.asarray(result.perms["t"], dtype=float)
    t0 = np.asarray(result.perms["t0"], dtype=float)
    near = np.isclose(t, t0, rtol=1e-9, atol=0.0)
    return int(np.sum(near & (t < t0))), int(np.sum(near))


@pytest.mark.parametrize(
    "weighted,weight_permutation",
    [(True, "diss"), (True, "group"), (False, None)],
    ids=["diss", "group", "unweighted"],
)
@pytest.mark.parametrize("n,sizes", [(7, (3, 4)), (9, (4, 5)), (8, (4, 4))])
def test_group_preserving_permutations_tie_with_t0(weighted, weight_permutation, n, sizes):
    rng = np.random.default_rng(5)
    points = rng.normal(size=(n, 3))
    diss = np.sqrt(((points[:, None] - points[None]) ** 2).sum(-1))
    group = np.repeat([0, 1], sizes)
    weights = rng.uniform(1, 3, n)
    options = {"weights": weights, "weight_permutation": weight_permutation} if weighted else {}
    result = tx.dissassoc(diss, group, R=4000, random_state=1, **options)
    below, ties = _below_t0_ties(result)
    assert ties > 0  # the draw contains group-preserving permutations
    assert below == 0
