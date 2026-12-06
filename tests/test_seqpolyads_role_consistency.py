"""seqpolyads refuses roles R's rbind refuses (TX-INT-20261122-012).

R stacks the roles with ``rbind.stslist``, which stops for roles with and without
weights and for roles whose ``nr`` or ``void`` texts differ (``stslist-methods.R:120-142``).
traminex silently dropped every weight when one role had none, returning the
unweighted result. Expected messages: R's, from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import re

import pytest
from r_goldens_integrated_audit import r_value

import traminex as tx


def _role(rows, **kwargs):
    return tx.seqdef([list(row) for row in rows], alphabet=["a", "b", "c"], **kwargs)


def test_roles_with_and_without_weights_are_refused():
    weighted = _role(["abc", "bba"], weights=[1, 5])
    unweighted = _role(["cba", "aab"])
    message = r_value("seqpolyads_mixed_weights", "error")
    with pytest.raises(ValueError, match=re.escape(message)):
        tx.seqpolyads([weighted, unweighted], T=5, s=7)
    with pytest.raises(ValueError, match=re.escape(message)):
        tx.seqpolyads([unweighted, weighted], T=5, s=7)


def test_roles_with_different_missing_texts_are_refused():
    first = _role(["cba", "aab"])
    second = _role(["cba", "aab"], nr="#")
    with pytest.raises(ValueError, match=re.escape(r_value("seqpolyads_nr_mismatch", "error"))):
        tx.seqpolyads([first, second], T=5, s=7)


def test_control_all_weighted_and_all_unweighted_roles_run():
    weighted = [_role(["abc", "bba"], weights=[1, 5]), _role(["cba", "aab"], weights=[2, 1])]
    unweighted = [_role(["abc", "bba"]), _role(["cba", "aab"])]
    assert tx.seqpolyads(weighted, T=5, s=7) is not None
    assert tx.seqpolyads(unweighted, T=5, s=7) is not None
