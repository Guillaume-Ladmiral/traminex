"""Four small plot defects (TX-INT-20261122-076).

(a) Column labels given as a NumPy array or pandas Index were drawn as numbers; any sequence
of labels is drawn, as R draws its column names.
(b) A grouped modal-state plot listed "missing" in its legend with the default
include_missing=False; R lists it only with with.missing, which d, Ht, dH, mt and ms default
to FALSE (seqplot.R:131, 390-393, 441), while index and frequency plots keep it.
(c) The representative marked on weighted data was the unweighted medoid; it is the
weighted one, as R's disscenter(weights=) gives.
(d) seqdiffplot refused two statistics (KeyError) and R's "Variance" and "Residuals"; they
are drawn as R's plot.seqdiff draws them (seqdiff.R:98-160). A refused statistic leaves
no figure open (TX-FIX-20261122-041).
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt  # noqa: E402

import traminex as tx  # noqa: E402
from traminex.sequences import STSList  # noqa: E402
from traminex.visualization.plots import (  # noqa: E402
    cluster_chronograms_with_representatives,
    seqdiffplot,
    seqplot,
    sequence_index_plot,
)


@pytest.mark.parametrize("labels", [np.array(["a", "b", "c", "d"]), pd.Index(["a", "b", "c", "d"])])
def test_array_column_labels_are_drawn(labels):
    x = STSList(data=np.array([[0, 1, 0, 1], [1, 1, 0, 0]]), alphabet=["A", "B"], xtlab=labels)
    fig, ax = sequence_index_plot(x)
    fig.canvas.draw()
    assert [t.get_text() for t in ax.get_xticklabels()] == ["a", "b", "c", "d"]
    plt.close("all")


def _legend_texts(fig):
    legends = list(fig.legends) + [a.get_legend() for a in fig.axes if a.get_legend()]
    return [t.get_text() for legend in legends for t in legend.get_texts()]


def test_missing_enters_the_legend_only_with_include_missing():
    rng = np.random.default_rng(21)
    data = rng.choice(["Work", "Edu", "Home"], size=(10, 6)).astype(object)
    data[3, 2] = None
    x = tx.seqdef(pd.DataFrame(data))
    group = np.array(["F", "M"] * 5)
    fig, _ = seqplot(x, type="ms", group=group)
    assert "missing" not in _legend_texts(fig)
    fig, _ = seqplot(x, type="ms", group=group, include_missing=True)
    assert "missing" in _legend_texts(fig)
    fig, _ = seqplot(x, type="i", group=group)
    assert "missing" in _legend_texts(fig)
    plt.close("all")


def test_the_marked_representative_is_the_weighted_medoid():
    x = tx.seqdef(
        pd.DataFrame([list("AAAA"), list("AAAB"), list("AABB"), list("ABBB")]),
        weights=np.array([10.0, 1, 1, 1]),
    )
    D = np.abs(np.arange(4)[:, None] - np.arange(4)[None, :]).astype(float)
    weighted = tx.disscenter(D, weights=np.array([10.0, 1, 1, 1]), medoids_index="first")
    assert int(weighted) == 0 and int(tx.disscenter(D, medoids_index="first")) == 1
    fig, axes = cluster_chronograms_with_representatives(
        x, np.zeros(4, dtype=int), D, ncols=1, nrows=1
    )
    marks = axes[0, 0].lines[0].get_ydata().tolist()
    assert ["AB"[int(v)] for v in marks] == list("AAAA")
    plt.close("all")


def _diff_inputs():
    rng = np.random.default_rng(9)
    return tx.seqdef(pd.DataFrame(rng.choice(list("ABC"), size=(24, 6)).astype(object))), np.repeat(
        ["g1", "g2", "g3"], 8
    )


def test_two_statistics_and_r_names_are_drawn():
    x, group = _diff_inputs()
    out = tx.seqdiff(x, group, method="LCS")
    fig, ax = seqdiffplot(x, group, stat=["Pseudo R2", "Pseudo F"])
    np.testing.assert_allclose(ax.lines[0].get_ydata(), out["stat"]["Pseudo R2"])
    np.testing.assert_allclose(fig.axes[1].lines[0].get_ydata(), out["stat"]["Pseudo F"])
    _, ax = seqdiffplot(x, group, stat="Residuals")
    expected = out["discrepancy"]["Total"] * (1 - out["stat"]["Pseudo R2"])
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), expected)
    _, ax = seqdiffplot(x, group, stat="Variance")
    np.testing.assert_allclose(ax.lines[-1].get_ydata(), out["discrepancy"]["Total"])
    with pytest.raises(ValueError, match="Too many values"):
        seqdiffplot(x, group, stat=["Pseudo R2", "Pseudo F", "Levene"])
    plt.close("all")


@pytest.mark.parametrize(
    "stat", ["nonsense", ["Pseudo R2", "nonsense"], ["Pseudo R2", "Pseudo F", "Levene"]]
)
def test_a_refused_stat_leaves_no_figure_open(stat):
    # The figure is created before the statistic is checked; the error path closes it
    # (TX-FIX-20261122-041: the repair of (d) had moved the closing decorator off
    # seqdiffplot, so each refusal left one open figure).
    x, group = _diff_inputs()
    plt.close("all")
    with pytest.raises(ValueError):
        seqdiffplot(x, group, stat=stat)
    assert plt.get_fignums() == []
