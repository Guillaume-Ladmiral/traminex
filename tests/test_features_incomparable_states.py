"""seqcost FEATURES refuses a pair of states that no feature compares (reviewer item G4B-03).

When a feature is missing for a state, or every weight is zero, daisy leaves some pairs of
states without a comparable feature and their cost undefined; R's ``seqcost`` then stops
in ``checkcost`` ("missing value where TRUE/FALSE needed"). traminex returned NaN costs
and a NaN indel silently. Expected outcome: R's refusal, from
``make_goldens_integrated_audit_fixes.R``; traminex's message starts with R's text and
says why.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
import pytest
from r_goldens_integrated_audit import r_value

import traminex as tx


@pytest.mark.parametrize(
    "case,features,weights",
    [
        ("features_incomparable_na", pd.DataFrame({"f": [np.nan, 1.0, 2.0]}), None),
        (
            "features_incomparable_zero_weights",
            pd.DataFrame({"f": [0.0, 1, 2], "g": [1.0, 2, 3]}),
            [0, 0],
        ),
    ],
)
def test_incomparable_states_are_refused_as_r_refuses_them(case, features, weights):
    x = tx.seqdef([list("ABC"), list("BCA")])
    with pytest.raises(ValueError, match=re.escape(r_value(case, "error"))):
        tx.seqcost(x, "FEATURES", state_features=features, feature_weights=weights)


def test_control_comparable_features_still_give_costs():
    x = tx.seqdef([list("ABC"), list("BCA")])
    costs = tx.seqcost(x, "FEATURES", state_features=pd.DataFrame({"f": [0.0, 1.0, 2.0]}))
    assert np.isfinite(np.asarray(costs["sm"], dtype=float)).all()
