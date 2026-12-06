"""The mean-time plot's missing bar takes the user palette's missing entry (reviewer item G10-05).

A colour list with one entry more than the real states gives that entry to the missing
state in every renderer (as R appends missing.color to cpal); seqmtplot coloured its missing
bar with ``missing_color`` regardless. Without such an entry it keeps ``missing_color``.
"""

from __future__ import annotations

import pytest

pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgba  # noqa: E402

import traminex as tx  # noqa: E402
from traminex.visualization.plots import seqmtplot  # noqa: E402


def _bar_colours(cpal):
    x = tx.seqdef([["A", None, "B"], ["A", "A", "B"]])
    fig, ax = seqmtplot(x, cpal=cpal, include_missing=True)
    colours = [tuple(p.get_facecolor()) for p in ax.patches]
    plt.close(fig)
    return colours, to_rgba(x.missing_color)


def test_a_user_missing_entry_colours_the_missing_bar():
    colours, _ = _bar_colours(["red", "blue", "orange"])
    assert colours[-1] == to_rgba("orange")


def test_without_a_missing_entry_the_missing_colour_stays():
    colours, missing = _bar_colours(["red", "blue"])
    assert colours[-1] == missing
