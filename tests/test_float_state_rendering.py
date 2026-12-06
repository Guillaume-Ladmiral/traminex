"""Double states are named as R's as.character names them (TX-INT-20261122-016).

R's ``seqdef`` turns a numeric matrix into text with ``as.character``: 15 significant
digits, then fixed notation unless scientific is shorter. traminex's state renderer
used ``format(x, ".15g")`` against NumPy's scientific form, so two distinct 16-digit
states merged into ``'1.23456789012346e+15'``, ``3e-4`` read ``'0.0003'`` and an
integral ``5844883900700000`` read ``'5.8448839007e+15'``. Expected values: R's own
alphabet and sequences, from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_texts

from traminex import seqdef

CASES = {
    "merge16": [
        [1234567890123456.0, 1234567890123457.0, 2.0],
        [2.0, 1234567890123456.0, 1234567890123457.0],
    ],
    "small": [[3 * 1e-4, 1.0], [1.0, 2.0]],
    "integral_1e15": [[5844883900700000.0, 1.0], [1.0, 2.0]],
    "mixed": [[0.1 + 0.2, 1e5, 123456.0], [-2.5, 1e-15, 1 / 3]],
}


@pytest.mark.parametrize("case", sorted(CASES))
def test_seqdef_names_double_states_as_r(case):
    result = seqdef(np.array(CASES[case], dtype=float))
    assert list(result.alphabet) == r_texts(f"float_states_{case}", "alphabet")
    assert result.to_strings() == r_texts(f"float_states_{case}", "sequences")


def test_distinct_sixteen_digit_states_stay_distinct():
    result = seqdef(np.array(CASES["merge16"], dtype=float))
    assert len(result.alphabet) == 3
