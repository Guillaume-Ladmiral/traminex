"""seqecreate reads dates as R does and refuses date-times (TX-INT-20261122-019).

R's ``seqecreate`` takes ``as.double`` of the timestamps: days since 1970-01-01 for a
``Date`` and seconds for a ``POSIXct``. traminex passed pandas timestamps through
``pd.to_numeric``, giving int64 nanoseconds silently (``1.577837e+18-(a)-1.728e+14-(b)``).
Dates (``datetime.date`` and day-precision ``datetime64``) now give R's days; a
date-time (pandas ``Timestamp``, ``datetime64`` finer than a day, ``datetime.datetime``)
is refused, because a pandas date-time could stand for either R class and a naive one has
no unambiguous R counterpart. Expected values: R's sequences from
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import datetime

import numpy as np
import pandas as pd
import pytest
from r_goldens_integrated_audit import r_numbers, r_texts

import traminex as tx


@pytest.mark.parametrize(
    "timestamps",
    [
        pytest.param([datetime.date(2020, 1, 1), datetime.date(2020, 1, 3)], id="python-dates"),
        pytest.param(
            np.array(["2020-01-01", "2020-01-03"], dtype="datetime64[D]"), id="numpy-days"
        ),
    ],
)
def test_dates_become_rs_days(timestamps):
    result = tx.seqecreate(id=[1, 1], timestamp=timestamps, event=["a", "b"])
    assert [str(sequence) for sequence in result] == r_texts("seqecreate_date", "sequence")


def test_day_numbers_equal_rs_as_double_of_the_dates():
    result = tx.seqecreate(id=[1, 1], timestamp=[18262.0, 18264.0], event=["a", "b"])
    np.testing.assert_array_equal(r_numbers("seqecreate_date", "as_double"), [18262.0, 18264.0])
    assert [str(sequence) for sequence in result] == r_texts("seqecreate_date", "sequence")


@pytest.mark.parametrize(
    "timestamps",
    [
        pytest.param(pd.to_datetime(["2020-01-01", "2020-01-03"]), id="pandas-naive"),
        pytest.param(
            pd.to_datetime(["2020-01-01", "2020-01-03"]).tz_localize("UTC"), id="pandas-utc"
        ),
        pytest.param(
            [datetime.datetime(2020, 1, 1), datetime.datetime(2020, 1, 3)], id="python-datetimes"
        ),
        pytest.param(
            np.array(["2020-01-01T00", "2020-01-03T00"], dtype="datetime64[h]"), id="numpy-hours"
        ),
    ],
)
def test_date_times_are_refused_with_a_conversion_hint(timestamps):
    with pytest.raises(TypeError, match="date-times"):
        tx.seqecreate(id=[1, 1], timestamp=timestamps, event=["a", "b"])
