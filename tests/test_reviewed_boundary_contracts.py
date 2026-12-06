"""Discriminating boundaries from the November consumed-surface review.

The old mutation sample is a lead, not a list of established defects. These
tests pin independently observable warnings, geometry and inclusive limits.
"""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import traminex as tx
from traminex._categorical_order import r_string_to_double
from traminex.visualization.plots.distribution import state_distribution_plot


def test_rank_warning_names_only_terms_that_add_no_rank():
    points = np.arange(6, dtype=float)
    outcomes = np.array([0, 2, 1, 4, 3, 2], dtype=float)
    distance = np.abs(outcomes[:, None] - outcomes[None, :])
    with pytest.warns(UserWarning, match=r"no test: \['constant'\]"):
        result = tx.dissmfacw(distance, {"x": points, "constant": np.ones(6)}, nperm=1)
    table = result.mfac.set_index("Variable")
    assert np.isnan(table.loc["constant", "PseudoF"])
    assert np.isfinite(table.loc["x", "PseudoF"])


@pytest.mark.parametrize("text, expected", [("Infinity", np.inf), ("-INFINITY", -np.inf)])
def test_r_numeric_reader_consumes_the_whole_infinity_token(text, expected):
    assert r_string_to_double(text) == expected
    assert r_string_to_double(text + "junk") is None


def test_distribution_ticks_share_the_bar_centres():
    sequences = tx.seqdef([["A", "B", "A"]], start=10, xtstep=1)
    fig, ax = plt.subplots()
    try:
        state_distribution_plot(sequences, ax=ax)
        np.testing.assert_array_equal(ax.get_xticks(), [1, 2, 3])
        centres = [bar.get_x() + bar.get_width() / 2 for bar in ax.patches[:3]]
        np.testing.assert_allclose(centres, ax.get_xticks(), rtol=0, atol=1e-15)
        assert [ax.xaxis.get_major_formatter()(v) for v in [1, 2, 3]] == [
            "10",
            "11",
            "12",
        ]
    finally:
        plt.close(fig)


@pytest.mark.parametrize("count_method", ["CWIN", "CMINWIN", "CDIST"])
def test_event_start_at_age_max_is_included(count_method):
    events = tx.seqecreate(id=["p"], timestamp=[2.0], event=["A"])
    subsequences = tx.seqefsub(events, min_support=1, max_k=1)

    def counts(limit):
        constraint = tx.seqeconstraint(
            count_method=count_method,
            age_min=0,
            age_max=limit,
            age_max_end=4,
            window_size=1,
        )
        return tx.seqeapplysub(subsequences, constraint=constraint).iloc[0, 0]

    assert counts(2.0) > 0
    assert counts(np.nextafter(2.0, 0.0)) == 0
