"""seqemlt weights each case once in its transition rates, correcting R (TX-INT-20261122-006).

R's seqemlt multiplies the disjunctive table by the weights and then takes the cross product
of two weighted columns over the weighted count (seqemlt.R:51-82), so the weights enter
squared: rates exceed 1 (2.33 for A.1 with weights 1, 2, 1, 3, 1) and double when every
weight doubles (generator rows seqemlt_weight_scale_*). A transition rate is
sum(w * d_i * d_j) / sum(w * d_i): weighting a case by 3 equals repeating it three times,
and the scale of the weights does not matter. traminex copied R; it now weights once.
"""

from __future__ import annotations

import numpy as np
from r_goldens_integrated_audit import r_numbers

import traminex as tx

_ROWS = [list("AAB"), list("ABB"), list("BBA"), list("AAA"), list("BAB")]
_WEIGHTS = [1, 2, 1, 3, 1]


def _emlt(rows, weights=None):
    return tx.seqemlt(tx.seqdef(rows, weights=weights))


def test_r_squares_the_weights():
    once = r_numbers("seqemlt_weight_scale_1", "transrate_row1")
    twice = r_numbers("seqemlt_weight_scale_2", "transrate_row1")
    assert once[0] > 1 and np.allclose(twice, 2 * once)


def test_weighted_rates_equal_replicated_rates():
    replicated = [row for row, w in zip(_ROWS, _WEIGHTS) for _ in range(w)]
    weighted, copies = _emlt(_ROWS, _WEIGHTS), _emlt(replicated)
    for field in ("sit_transrate", "sit_profil", "distance_matrix", "correlation", "sdev"):
        np.testing.assert_allclose(
            np.asarray(getattr(weighted, field), dtype=float),
            np.asarray(getattr(copies, field), dtype=float),
            rtol=1e-12,
            atol=1e-14,
            equal_nan=True,
            err_msg=field,
        )


def test_rates_do_not_depend_on_the_weight_scale():
    base = _emlt(_ROWS, _WEIGHTS).sit_transrate
    doubled = _emlt(_ROWS, [2 * w for w in _WEIGHTS]).sit_transrate
    np.testing.assert_allclose(doubled, base, rtol=1e-12, equal_nan=True)
    assert np.nanmax(base) <= 1.0 + 1e-12
