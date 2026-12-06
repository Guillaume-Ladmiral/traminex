"""seqrep reports the criterion's scores and checks the matrix size (TX-INT-20261122-068).

(a) With ``criterion="density"`` and a user ``score``, R ranks by the density scores and
reports them (dissrep.R:39-76, ``attr(, "Scores")``); traminex ranked the same way but
returned the user's score as ``scores``. (b) A 6 x 6 matrix for 7 sequences was used
silently; it is refused, as ``seqrep_grp`` refuses it and as R stops.
"""

from __future__ import annotations

import warnings

import numpy as np
import pytest

import traminex as tx


def _data():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        x = tx.seqdef([list(s) for s in ("AAB", "ABB", "BBA", "AAA", "BAB", "ABA", "BBB")])
    return x, np.asarray(tx.seqdist(x, method="HAM"), dtype=float)


def test_reported_scores_are_the_criterion_scores():
    x, D = _data()
    with_user = tx.seqrep(x, diss=D, criterion="density", score=np.arange(7) * 100.0)
    without = tx.seqrep(x, diss=D, criterion="density")
    np.testing.assert_array_equal(with_user["scores"], without["scores"])
    np.testing.assert_array_equal(with_user["rep_indices"], without["rep_indices"])


def test_a_matrix_of_the_wrong_size_is_refused():
    x, D = _data()
    with pytest.raises(ValueError, match="diss must be a square matrix with one row per sequence"):
        tx.seqrep(x, diss=D[:6, :6], criterion="density")
