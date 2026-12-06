"""cluster_summary lists real states only and documents that it is unweighted (reviewer item G9-10).

Its per-state columns included the missing and void markers (``state_*``, ``state_%``),
always 0 because the durations exclude them; those pseudo-state columns are gone, for both
marker representations. Sizes, mean durations and medoids do not use sequence weights; the
docstring now says so.
"""

from __future__ import annotations

import numpy as np

import traminex as tx
from traminex.sequences import STSList


def test_columns_are_the_real_states():
    x = tx.seqdef([["A", "B", None], ["A", "A", "B"], ["B", None, "B"]], right="DEL")
    summary = tx.cluster_summary(x, np.array([0, 0, 1]))
    assert [c for c in summary.columns if c.startswith("state_")] == ["state_A", "state_B"]
    np.testing.assert_allclose(summary["state_A"], [1.5, 0.0])


def test_both_marker_representations_give_the_same_columns():
    external = STSList(
        data=np.array([[0, 1, 3], [1, 1, 2]]), alphabet=["A", "B"], nr_code=2, void_code=3
    )
    summary = tx.cluster_summary(external, np.array([0, 1]))
    assert [c for c in summary.columns if c.startswith("state_")] == ["state_A", "state_B"]


def test_the_docstring_says_weights_are_not_used():
    assert "weights are not used" in (tx.cluster_summary.__doc__ or "")
