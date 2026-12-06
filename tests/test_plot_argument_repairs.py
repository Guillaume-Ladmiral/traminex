"""Three small plot argument repairs (reviewer items G10-08, G10-13, G10-14).

- G10-08: R seqplot arguments that the chosen renderer does not take (xtlab, xtstep,
  tick_last, ltext, use_layout, idxs) reached it as raw "unexpected keyword" TypeErrors;
  seqplot now names them.
- G10-13: seqfrequency_plot put the most frequent sequence at the top with seaborn and at
  the bottom without; both now put it at the top.
- G10-14: cluster labels given as a 2-D array passed the length check and drew duplicated
  heat maps; labels must be one-dimensional.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt  # noqa: E402

import traminex as tx  # noqa: E402
from traminex.visualization.plots import (  # noqa: E402
    cluster_chronograms_with_representatives,
    seqfrequency_plot,
    seqplot,
)

_X = tx.seqdef([list("AAB"), list("ABB"), list("AAB"), list("AAA")])


@pytest.mark.parametrize("name", ["xtlab", "xtstep", "tick_last", "ltext", "use_layout", "idxs"])
def test_r_only_arguments_are_named_by_seqplot(name):
    with pytest.raises(
        TypeError, match=rf"seqplot\(type='d'\) does not take R's argument\(s\) \['{name}'\]"
    ):
        seqplot(_X, type="d", **{name: 1})
    plt.close("all")


def test_both_frequency_renderers_put_the_most_frequent_sequence_on_top():
    pytest.importorskip("seaborn")
    tops = []
    for seaborn in (True, False):
        fig, ax = seqfrequency_plot(_X, seaborn=seaborn)
        fig.canvas.draw()
        labels = sorted(ax.get_yticklabels(), key=lambda t: t.get_window_extent().y0, reverse=True)
        tops.append(labels[0].get_text())
        plt.close(fig)
    assert tops[0] == tops[1] == "A/2-B/1"


def test_two_dimensional_labels_are_refused():
    D = np.ones((4, 4)) - np.eye(4)
    with pytest.raises(ValueError, match="labels must be one-dimensional"):
        cluster_chronograms_with_representatives(_X, np.zeros((4, 1), dtype=int), D)
    plt.close("all")
