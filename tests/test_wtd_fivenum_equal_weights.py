"""The weighted five numbers of equal weights are Tukey's five numbers (TX-INT-20261122-030).

R's wtd.fivenum.tmr (used by plot.seqrf's right panel) takes ``n = sum(weights)`` as the
number of observations when all weights are equal, so two distances of weight 2 give
indices past the data: R returns 0, 2, NA, NA, NA (generator rows
wtd_fivenum_equal_weights). traminex copied the formula and clipped the indices, giving
q1 2 and median 4 for distances 0 and 4. Equal weights now give R's ``fivenum`` of the
values (0, 0, 2, 4, 4), whatever the common weight; a recorded correction of R.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers, r_value

pytest.importorskip("matplotlib")
from traminex.visualization.plots.representatives import _wtd_fivenum  # noqa: E402


def test_r_fails_with_equal_weights_of_two():
    assert r_value("wtd_fivenum_equal_weights", "r_weights_2").endswith("NA NA NA")


@pytest.mark.parametrize("weight", [1.0, 2.0, 0.5])
def test_equal_weights_give_tukeys_five_numbers(weight):
    expected = r_numbers("wtd_fivenum_equal_weights", "fivenum")
    np.testing.assert_array_equal(_wtd_fivenum([0.0, 4.0], [weight, weight]), expected)
    odd = r_numbers("wtd_fivenum_equal_weights", "fivenum_odd")
    np.testing.assert_array_equal(_wtd_fivenum([1.0, 5.0, 2.0], [weight] * 3), odd)
