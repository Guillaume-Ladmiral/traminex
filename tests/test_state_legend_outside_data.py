"""State legends do not cover the data (reviewer item G10-12).

The reviewer found default legends on top of data in 8 of 14 images; the contact sheets in
the run's probes (probes/I/images/contact_sheet.png before, contact_sheet_after2.png
after) show the index, frequency, distribution, representative and grouped plots with the
"States" legend inside the plotting area. The renderers now draw it beside the plot (below
the panels of a grouped figure), as R draws its legend in its own region; the public
``state_legend(ax)`` keeps the caller's placement.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt  # noqa: E402

import traminex as tx  # noqa: E402
from traminex.visualization.plots import seqplot  # noqa: E402


def _data():
    rng = np.random.default_rng(5)
    states = ["Employed", "Education", "Home", "Unemployed"]
    return tx.seqdef(pd.DataFrame(rng.choice(states, size=(40, 12))))


def _overlaps(fig):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    legends = list(fig.legends) + [ax.get_legend() for ax in fig.axes if ax.get_legend()]
    assert legends
    boxes = [ax.get_window_extent(renderer) for ax in fig.axes if ax.get_visible()]
    return any(
        legend.get_window_extent(renderer).overlaps(box) for legend in legends for box in boxes
    )


@pytest.mark.parametrize("plot_type", ["i", "f", "d", "ms"])
def test_single_plot_legend_is_beside_the_data(plot_type):
    fig, _ = seqplot(_data(), type=plot_type)
    assert not _overlaps(fig)
    plt.close("all")


@pytest.mark.parametrize("plot_type", ["i", "d"])
def test_grouped_legend_is_below_the_panels(plot_type):
    fig, _ = seqplot(_data(), type=plot_type, group=np.repeat(["men", "women"], 20))
    assert not _overlaps(fig)
    plt.close("all")
