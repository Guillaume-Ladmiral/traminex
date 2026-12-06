"""The y labels of the mean-time, modal-state, entropy and distribution plots (reviewer item G10-15).

R appends "(n=N)" or "(weighted n=N)" to these y labels; traminex labels them with the
statistic's name alone ("Mean time", "State freq.", "Entropy", "Proportion"), while the
frequency plot keeps R's count. Recorded on the ledger rows as a re-expression; this test
pins the labels.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt  # noqa: E402

import traminex as tx  # noqa: E402
from traminex.visualization.plots import seqplot  # noqa: E402


@pytest.mark.parametrize(
    "plot_type,label",
    [
        ("mt", "Mean time"),
        ("ms", "State freq."),
        ("Ht", "Entropy"),
        ("d", "Proportion"),
        ("f", "Cum. % freq. (weighted n=5.5)"),
    ],
)
def test_y_labels(plot_type, label):
    x = tx.seqdef([list("AAB"), list("ABB"), list("BBA"), list("AAA")], weights=[1, 2, 1, 1.5])
    _, ax = seqplot(x, type=plot_type)
    axis = ax if hasattr(ax, "get_ylabel") else np.ravel(ax)[0]
    assert axis.get_ylabel() == label
    plt.close("all")
