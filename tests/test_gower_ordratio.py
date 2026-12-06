"""gower_distance ranks an ordratio feature, as cluster::daisy does (TX-INT-20261122-060).

daisy replaces a ratio-scaled variable declared ``ordratio`` by its ranks (mean ranks for
ties) before the range-scaled difference. traminex's raw-array ``gower_distance`` treated
it as numeric (10, 20, 40 gave 0.333 and 0.667 where daisy gives 0.5 and 0.5). Expected
values: R's Gower matrices, read from ``seqcost(method="FEATURES")`` (which calls daisy) in
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_matrix

from traminex.distances.costs import gower_distance


@pytest.mark.parametrize(
    "case,values", [("distinct", [10.0, 20.0, 40.0, 80.0]), ("ties", [10.0, 20.0, 20.0, 40.0])]
)
def test_ordratio_feature_is_ranked_as_daisy(case, values):
    result = gower_distance(np.array(values)[:, None], types=["ordratio"])
    np.testing.assert_allclose(result, r_matrix(f"gower_ordratio_{case}", "sm"), rtol=0, atol=1e-12)


def test_missing_values_are_left_out_of_the_ranks():
    with_missing = gower_distance(
        np.array([10.0, np.nan, 40.0, 80.0], dtype=object)[:, None], types=["ordratio"]
    )
    ranked = gower_distance(
        np.array([1.0, np.nan, 2.0, 3.0], dtype=object)[:, None], types=["numeric"]
    )
    np.testing.assert_allclose(with_missing, ranked, rtol=0, atol=1e-15)
