"""HAM refuses a substitution matrix whose size is not the alphabet's (TX-INT-20261122-057).

R stops for a 4 x 4 matrix on three states, for HAM ("number of items to replace is not a
multiple of replacement length") as for OM (" [!] size of substitution cost matrix must be
3x3"); ``make_goldens_integrated_audit_fixes.R`` records both. traminex refused it for OM
but returned HAM distances, although the ledger said HAM is checked.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_value

import traminex as tx


@pytest.mark.parametrize("method", ["HAM", "OM"])
def test_an_oversized_matrix_is_refused(method):
    x = tx.seqdef([list("ABC"), list("BCA"), list("CAB")], alphabet=list("ABC"))
    big = np.ones((4, 4)) - np.eye(4)
    assert r_value(f"{method.lower()}_oversized_sm", "error")  # R stops too
    with pytest.raises(ValueError, match=rf"{method} subm must be 3x3"):
        tx.seqdist(x, method, subm=big, **({"indel": 1.0} if method == "OM" else {}))


def test_control_a_matrix_of_the_right_size_is_accepted():
    x = tx.seqdef([list("ABC"), list("BCA"), list("CAB")], alphabet=list("ABC"))
    result = tx.seqdist(x, "HAM", subm=np.ones((3, 3)) - np.eye(3))
    np.testing.assert_array_equal(result, [[0, 3, 3], [3, 0, 3], [3, 3, 0]])
