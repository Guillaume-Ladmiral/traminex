"""The implicative plot's y limit and confidence labels follow R (reviewer item G10-10).

R's plot.seqimplic takes the y limit from all levels, also when ``only.levels`` shows some
(seqimplic.R:182-187), and labels each confidence line "Conf.  0.95" (lines 219-229).
traminex gave a subset its own limit and drew no label.
"""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("matplotlib")
import matplotlib.pyplot as plt  # noqa: E402

import traminex as tx  # noqa: E402
from traminex.visualization.plots import plot_seqimplic  # noqa: E402


def _implic():
    rng = np.random.default_rng(3)
    x = tx.seqdef(rng.choice(list("ABC"), size=(30, 5)))
    return tx.seqimplic(x, np.repeat(["g", "h", "k"], 10))


def test_a_level_subset_keeps_the_all_levels_limit():
    implic = _implic()
    fig, axes = plot_seqimplic(implic)
    full = np.ravel(axes)[0].get_ylim()
    fig2, axes2 = plot_seqimplic(implic, only_levels=[implic.levels[1]])
    assert np.ravel(axes2)[0].get_ylim() == full
    plt.close("all")


def test_each_confidence_line_is_labelled():
    fig, axes = plot_seqimplic(_implic(), conf_level=[0.95, 0.99])
    texts = [t.get_text() for t in np.ravel(axes)[0].texts]
    assert texts == ["Conf.  0.95", "Conf.  0.99"]
    plt.close("all")
