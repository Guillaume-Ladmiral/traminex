"""A finite event-hazard ordinate can have an unrepresentable weighted count."""

import matplotlib.pyplot as plt
import numpy as np
import pytest

import traminex as tx


@pytest.mark.parametrize("mass", [1.0, 1e308, np.nextafter(0.0, 1.0), 0.0])
def test_hazard_divides_by_the_number_of_sequences_before_rounding(mass):
    events = tx.seqecreate(id=["p", "q", "r"], timestamp=[1, 1, 1], event=["A", "A", "B"])
    events.weights = [mass] * 3
    figure, axes = tx.seqedplot(events, type="hazard", ages=(0, 2), breaks=2)
    try:
        observed = {line.get_label(): line.get_ydata().tolist() for line in axes[0].lines}
        assert observed == {
            "A": [float(np.longdouble(mass) * 2 / 3), 0.0],
            "B": [float(np.longdouble(mass) / 3), 0.0],
        }
    finally:
        plt.close(figure)
