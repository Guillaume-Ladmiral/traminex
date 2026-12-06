"""A ListedColormap colours states like a colour list (TX-INT-20261122-029).

A user ListedColormap was sampled at the centres of len(alphabet) bands, markers included,
so with a void marker in the alphabet the colours red, green, blue gave A red, B green and
C green. A colour list gives entry k to state k; a ListedColormap object now does the same.
Named colormaps keep their documented band sampling.
"""

from __future__ import annotations

import pytest

pytest.importorskip("matplotlib")
from matplotlib.colors import ListedColormap, to_rgba  # noqa: E402

import traminex as tx  # noqa: E402
from traminex.visualization.palette import ensure_cmap  # noqa: E402


def _colors(x, cmap):
    resolved = ensure_cmap(x, cmap)
    real = [k for k in range(len(x.alphabet)) if k not in (x.nr_code, x.void_code)]
    return [tuple(resolved(k)) for k in real]


def test_a_listed_colormap_matches_the_same_list_with_a_marker():
    x = tx.seqdef([["A", "B", "C"], ["A", "B", None]], right="DEL")
    names = ["red", "green", "blue"]
    expected = [to_rgba(name) for name in names]
    assert _colors(x, ListedColormap(names)) == expected
    assert _colors(x, names) == expected


def test_without_markers_nothing_changes():
    x = tx.seqdef([["A", "B", "C"], ["C", "B", "A"]])
    names = ["red", "green", "blue"]
    assert _colors(x, ListedColormap(names)) == [to_rgba(name) for name in names]
