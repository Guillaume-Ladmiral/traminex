"""A numeric column beside a character column keeps its values' text (reviewer item G2-06).

R's ``seqdef`` turns a data frame into a character matrix with ``as.matrix``, which pads
the numbers of a numeric column to a common width when another column is character: the
values 1, 5 and 10 become the states " 1", " 5" and "10", states that do not occur in the
data, and the padding decides their order. traminex keeps each value's own text, ordered as
R orders those texts (a recorded correction of R). Expected values: R's alphabets from
``make_goldens_integrated_audit_fixes.R``, for the mixed frame and for the same texts given
as characters.
"""

from __future__ import annotations

import pandas as pd
from r_goldens_integrated_audit import r_texts

import traminex as tx


def test_r_pads_the_numbers_of_a_mixed_frame():
    assert r_texts("seqdef_mixed_frame_padding", "alphabet")[:3] == [" 1", " 5", "10"]


def test_traminex_keeps_the_values_text_in_r_order():
    mixed = tx.seqdef(pd.DataFrame({"a": [1, 5, 10], "b": ["x", "y", "z"]}))
    assert list(tx.alphabet(mixed)) == r_texts("seqdef_mixed_frame_padding", "text_alphabet")
    assert mixed.to_strings() == ["1-x", "5-y", "10-z"]
