"""seqrep_grp forwards weighted to the distance it computes (TX-INT-20261122-024).

R's ``seqrep.grp`` passes every argument that ``seqdist`` takes on to it, ``weighted``
included (``seqrep-grp.R:30-35``). traminex computed the distances without it, so
``weighted=False`` still used the weighted transition rates (OM with TRATE costs) and the
weighted CHI2 marginals. Expected values: R's statistics tables from
``make_goldens_integrated_audit_fixes.R`` (24 weighted sequences, groups x and y).
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers

import traminex as tx

GENERATOR = (
    Path(__file__).resolve().parents[1] / "scripts/r_goldens/make_goldens_integrated_audit_fixes.R"
)


def _r_vector(name: str) -> list[str]:
    text = GENERATOR.read_text(encoding="utf-8")
    body = re.search(rf"^{name} <- c\((.*?)\n\)", text, flags=re.S | re.M).group(1)
    return [item.strip().strip('"') for item in body.replace("\n", " ").split(",") if item.strip()]


def _data():
    rows = _r_vector("grp_rows")
    weights = np.array([float(value) for value in _r_vector("grp_w")])
    groups = np.array(_r_vector("grp_g"), dtype=object)
    return tx.seqdef([list(row) for row in rows], weights=weights), groups


@pytest.mark.parametrize(
    "name,kwargs",
    [("om_trate", {"method": "OM", "subm": "TRATE"}), ("chi2", {"method": "CHI2", "step": 2})],
)
def test_unweighted_representative_statistics_match_r(name, kwargs):
    x, groups = _data()
    result = tx.seqrep_grp(x, groups, weighted=False, ret="stat", **kwargs)
    for level in ("x", "y"):
        table = result[level]
        np.testing.assert_allclose(
            table["SD"].to_numpy(dtype=float),
            r_numbers(f"seqrep_grp_unweighted_{name}_{level}", "SD"),
            rtol=0,
            atol=1e-9,
        )
        np.testing.assert_allclose(
            table["Q"].to_numpy(dtype=float),
            r_numbers(f"seqrep_grp_unweighted_{name}_{level}", "Q"),
            rtol=0,
            atol=1e-9,
        )
