"""The low-level pairwise refuses the norm spellings seqdist refuses (TX-INT-20261122-058).

seqdist accepts its norm names case-insensitively but refuses padded text and the empty
string (batch-9 review M-4). The OM-family spell and warp methods of the low-level
``pairwise`` (TWED, OMslen, OMspell, OMloc, OMstran) stripped and lowercased the value and
read ``""`` as no normalization. The meaning of every accepted spelling is unchanged; in
particular the low-level ``"length"`` of the classic methods keeps its documented meaning
(the raw distance over the longer length for OM), which weightedcluster relies on.
"""

from __future__ import annotations

import numpy as np
import pytest

from traminex import seqdef, seqdist
from traminex.distances import pairwise

CODES = np.array([[0, 1, 2, 0], [1, 1, 0, 2], [2, 0, 1, 1]])
TWED = {"method": "TWED", "nu": 0.5, "h": 0.5}


@pytest.mark.parametrize("norm", [" maxdist ", "", "maxdist ", "\\tgmean"])
def test_padded_or_empty_norm_is_refused_like_seqdist(norm):
    with pytest.raises(ValueError, match="norm"):
        pairwise(CODES, norm=norm, **TWED)
    x = seqdef([list("ABCA"), list("BBAC"), list("CABB")])
    with pytest.raises(ValueError, match="norm"):
        seqdist(x, norm=norm, **TWED)


def test_case_variants_stay_accepted_with_the_same_meaning():
    np.testing.assert_array_equal(
        pairwise(CODES, norm="MAXDIST", **TWED), pairwise(CODES, norm="maxdist", **TWED)
    )


def test_control_low_level_length_keeps_its_documented_meaning():
    raw = pairwise(CODES, method="OM")
    np.testing.assert_allclose(pairwise(CODES, method="OM", norm="length"), raw / CODES.shape[1])
