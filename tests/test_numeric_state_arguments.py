"""State arguments given as numbers, and seqindic's "Develop" (TX-INT-20261122-075).

R compares state arguments with ``%in%``, which turns numbers into text, so on an alphabet
of digit texts ``seqipos(pos.states = c(1, 2))``, ``seqintegr(state = 1)`` and
``seqtrate(sel.states = c(1, 2))`` work. traminex refused the first two (a TypeError and
"state 1 not in the alphabet!") while ``seqtrate`` used Python's ``str()`` (so 1.0 became
"1.0"). All three now convert a non-text argument as R's ``as.character`` does (1 and 1.0
are "1"). ``seqindic`` drops "Develop" silently, as R does (seqindic.R:21), where traminex
refused it. Expected values: R's output from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import numpy as np
import pytest
from r_goldens_integrated_audit import r_numbers, r_texts

import traminex as tx

_S = tx.seqdef([["1", "2", "3", "1"], ["2", "2", "3", "3"]])


@pytest.mark.parametrize("states", [[1, 2], [1.0, 2.0], [np.int64(1), "2"]])
def test_seqipos_takes_numeric_states(states):
    expected = r_numbers("numeric_state_args", "seqipos").tolist()
    assert np.ravel(tx.seqipos(_S, pos_states=states)).tolist() == expected
    assert np.ravel(tx.seqipos(_S, pos_states=["1", "2"])).tolist() == expected


@pytest.mark.parametrize("state", [1, 1.0, np.int64(1)])
def test_seqintegr_takes_a_numeric_state(state):
    expected = r_numbers("numeric_state_args", "seqintegr").tolist()
    assert np.ravel(tx.seqintegr(_S, state=state)).tolist() == expected


@pytest.mark.parametrize("states", [[1, 2], [1.0, 2.0]])
def test_seqtrate_reads_numeric_states_as_r_text(states):
    r_rates = r_numbers("numeric_state_args", "seqtrate").reshape(2, 2, order="F")
    np.testing.assert_allclose(np.asarray(tx.seqtrate(_S, sel_states=states)), r_rates)


def test_seqindic_drops_develop():
    with_lgth = tx.seqindic(_S, indic=["Develop", "lgth"])
    assert list(with_lgth.columns) == r_texts("seqindic_develop", "columns_with_lgth")
    alone = tx.seqindic(_S, indic="Develop")
    assert list(alone.shape) == r_numbers("seqindic_develop", "dim_alone").tolist()


def test_an_absent_state_is_still_refused():
    with pytest.raises(ValueError, match="invalid values in pos_states: 7"):
        tx.seqipos(_S, pos_states=[7])
    with pytest.raises(ValueError, match="state 7 not in the alphabet"):
        tx.seqintegr(_S, state=7)
