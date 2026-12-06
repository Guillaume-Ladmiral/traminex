"""Survival estimates do not depend on row-ID values (TX-INT-20261122-001).

TraMineRextras' ``seqsurv`` resets the row names to positions before it builds the
spells (``SOURCES/TraMineRextras/R/seqsurv.R:14``), so its estimates are the same
whatever IDs the object carries. Live R 4.6.2 / TraMineRextras 0.6.9 confirmed that
reversed, text and non-positional IDs give results identical to the default ones on
``fixture_a``'s weighted data (run traminex-fix-20261122T152121Z, probe
``p001_survival_ids.R``). The expected values are therefore the existing R golden
``seqsurv_A_w`` (``scripts/r_goldens/make_goldens_seqsurv.R``), for every ID choice.
traminex took the IDs that ``STS_to_SPELL`` returns (the object's IDs since
2026-10-17) as one-based row positions: reversed IDs applied another person's weight,
text IDs raised ValueError and IDs beyond the row count raised IndexError.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pytest
from corestats_fixtures import ALPH_A, SEQS_A, WEIGHTS
from r_goldens_utils import R_GOLDEN_ATOL, load_golden

from traminex import seqdef
from traminex.stats_p2 import seqsurv
from traminex.visualization.plots.survival import seqsplot, seqsurvplot

ID_CHOICES = [
    pytest.param([4, 3, 2, 1], id="reversed-integers"),
    pytest.param(["p", "q", "r", "s"], id="text"),
    pytest.param([10, 20, 30, 40], id="beyond-row-count"),
    pytest.param([2.5, "x", True, 7], id="mixed-types"),
]


def _weighted(ids):
    kwargs = {} if ids is None else {"id": ids}
    return seqdef(np.array(SEQS_A, dtype=object), alphabet=ALPH_A, weights=WEIGHTS, **kwargs)


def _stacked(result, x):
    rows = []
    for state in result.states:
        code = list(x.alphabet).index(state) + 1
        rows.extend([code, *row[:5]] for row in result.curves[state])
    return np.asarray(rows, dtype=float)


@pytest.mark.parametrize("ids", ID_CHOICES)
def test_seqsurv_matches_the_r_golden_for_any_row_ids(ids):
    x = _weighted(ids)
    np.testing.assert_allclose(
        _stacked(seqsurv(x), x),
        load_golden("seqsurv_A_w"),
        rtol=0,
        atol=R_GOLDEN_ATOL,
        equal_nan=True,
    )


def test_reversed_ids_keep_each_persons_weight():
    # Person 1 (weight 1) has an A spell of length 2 and person 2 (weight 3) one of
    # length 1, both ended. Kaplan-Meier at time 1: 4 at risk, the weight-3 spell ends,
    # so the survival is 1 - 3/4 = 0.25 whatever the IDs (live R gives 0.25 for id=c(2, 1)).
    x = seqdef([["A", "A", "B"], ["B", "A", "B"]], alphabet=["A", "B"], weights=[1, 3], id=[2, 1])
    curve = seqsurv(x).curves["A"]
    assert curve[0, 0] == 1.0
    assert curve[0, 1] == 4.0
    assert curve[0, 3] == pytest.approx(0.25, abs=1e-15)


@pytest.mark.parametrize("ids", ID_CHOICES)
def test_survival_plots_draw_the_default_id_curves(ids):
    def drawn(figure_and_axes):
        figure, axes = figure_and_axes
        try:
            return [np.asarray(line.get_ydata(), dtype=float) for line in axes.get_lines()]
        finally:
            plt.close(figure)

    reference = drawn(seqsurvplot(_weighted(None)))
    observed = drawn(seqsurvplot(_weighted(ids)))
    assert len(observed) == len(reference) > 0
    for got, want in zip(observed, reference):
        np.testing.assert_array_equal(got, want)

    group = ["g1", "g2", "g1", "g2"]
    reference_fig, _ = seqsplot(_weighted(None), group=group)
    observed_fig, _ = seqsplot(_weighted(ids), group=group)
    try:
        ref_lines = [line.get_ydata() for ax in reference_fig.axes for line in ax.get_lines()]
        got_lines = [line.get_ydata() for ax in observed_fig.axes for line in ax.get_lines()]
        assert len(got_lines) == len(ref_lines) > 0
        for got, want in zip(got_lines, ref_lines):
            np.testing.assert_array_equal(
                np.asarray(got, dtype=float), np.asarray(want, dtype=float)
            )
    finally:
        plt.close(reference_fig)
        plt.close(observed_fig)
