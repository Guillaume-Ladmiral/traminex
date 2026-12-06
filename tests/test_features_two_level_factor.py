"""seqcost FEATURES accepts a two-level factor declared asymm or symm (TX-INT-20261122-018).

R's ``seqcost(method="FEATURES")`` passes the features to ``cluster::daisy``, which takes
a two-level factor as a binary variable. traminex coded the categorical levels 1 and 2 and
then refused them as values outside {0, 1}. Expected values: R's cost matrices and indels
from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from r_goldens_integrated_audit import r_matrix, r_numbers

import traminex as tx


@pytest.mark.parametrize("kind", ["asymm", "symm"])
def test_two_level_factor_binary_feature_matches_r(kind):
    x = tx.seqdef([list("ABCD"), list("BBDA"), list("CDAB"), list("DABC")], alphabet=list("ABCD"))
    features = pd.DataFrame({"f": pd.Categorical(list("abba")), "x": [1, 2, 3, 4]})
    costs = tx.seqcost(x, "FEATURES", state_features=features, feature_type={kind: ["f"]})
    np.testing.assert_allclose(
        np.asarray(costs["sm"], dtype=float),
        r_matrix(f"features_two_level_{kind}", "sm"),
        rtol=0,
        atol=1e-12,
    )
    np.testing.assert_allclose(
        float(costs["indel"]),
        r_numbers(f"features_two_level_{kind}", "indel")[0],
        rtol=0,
        atol=1e-12,
    )
