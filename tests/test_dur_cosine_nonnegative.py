"""DUR's cosine distance is never negative (TX-INT-20261122-059).

The cosine distance 1 - cos(u, v) between two duration-share vectors lies in [0, 1], and
sequences with the same shares (a sequence and itself, or a reordering of it) are at 0.
traminex returned ``1 - cos`` with its rounding, so such pairs got -2.2e-16 (225 of 1,200
pairs with identical shares in the reviewer's sweep). Expected values: the definition.
"""

from __future__ import annotations

import numpy as np

from traminex.distances import pairwise


def test_identical_share_vectors_are_at_exactly_zero():
    a = np.array([1, 0, 0, 2, 0, 0, 1, 1, 0, 2, 2])
    b = np.array([1, 0, 0, 2, 1, 1, 0, 0, 2, 2, 0])  # a reordering of a: same shares
    result = pairwise(np.vstack([a, b, a]), method="DUR", metric="cos")
    np.testing.assert_array_equal(result, np.zeros((3, 3)))


def test_random_permutations_never_give_a_negative_distance():
    rng = np.random.default_rng(1)
    for _ in range(400):
        length, states = int(rng.integers(2, 12)), int(rng.integers(2, 7))
        a = rng.integers(0, states, length)
        result = pairwise(np.vstack([a, rng.permutation(a), a]), method="DUR", metric="cos")
        assert np.all(result == 0.0)


def test_control_different_shares_keep_their_cosine_distance():
    a, b = np.array([0, 0, 1, 1]), np.array([0, 0, 0, 1])
    u, v = np.array([0.5, 0.5]), np.array([0.75, 0.25])
    expected = 1.0 - u @ v / (np.linalg.norm(u) * np.linalg.norm(v))
    np.testing.assert_allclose(
        pairwise(np.vstack([a, b]), method="DUR", metric="cos")[0, 1], expected, rtol=1e-15
    )
