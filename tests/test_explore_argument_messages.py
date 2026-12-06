"""Named refusals for seqtree_fit's features and medoid_index's input.

- TX-INT-20261122-052: ``seqtree_fit(x, y, features="duration")`` matched no feature group
  (the tokens are durations, transitions and summary) and failed in scikit-learn with
  "Found array with 0 feature(s)". An unknown token is now refused by name, in every
  function that builds these features.
- Reviewer item medoid_index-type: ``medoid_index`` given a sequence object raised
  "'STSList' object has no attribute 'sum'". It now asks for a square distance matrix.
"""

from __future__ import annotations

import numpy as np
import pytest

import traminex as tx

pytest.importorskip("sklearn")

_X = tx.seqdef([list("AABB"), list("ABAB"), list("BBAA"), list("ABBA")])
_Y = ["p", "q", "p", "q"]


@pytest.mark.parametrize("features", ["duration", "durations+transition", ""])
def test_unknown_feature_tokens_are_named(features):
    with pytest.raises(
        ValueError, match="features must combine durations, transitions and summary"
    ):
        tx.seqtree_fit(_X, _Y, features=features)


@pytest.mark.parametrize("features", ["durations", "transitions+summary", "durations, summary"])
def test_known_tokens_still_fit(features):
    result = tx.seqtree_fit(_X, _Y, features=features, min_samples_leaf=1)
    assert len(result.feature_names) > 0


def test_medoid_index_asks_for_a_square_matrix():
    with pytest.raises(TypeError, match="D must be a square distance matrix"):
        tx.medoid_index(_X)
    with pytest.raises(ValueError, match="D must be a square distance matrix"):
        tx.medoid_index(np.zeros((2, 3)))
    assert tx.medoid_index(np.array([[0, 1, 4], [1, 0, 1], [4, 1, 0]])) == 1
