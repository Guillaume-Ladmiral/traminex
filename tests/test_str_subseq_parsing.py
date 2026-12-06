"""seqefsub parses user subsequences as R does (reviewer item G8-05).

R's seqecreatesub splits the text into transitions on ``)[[:space:]]*-[[:space:]]*(``, strips
one opening and one closing parenthesis per piece and splits events with ``strsplit(",")``,
which drops a trailing empty piece (seqecreate.R:144-164). traminex trimmed the whole text
first and kept the empty piece, so "(a,)" was refused while " (a)" and "(a) " were accepted
(R: the opposite). A single string was also read as a sequence of characters, where R reads
a string as one subsequence. Expected values: R's results from
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import pytest
from r_goldens_integrated_audit import r_value

import traminex as tx


def _events():
    return tx.seqecreate(id=[1, 1, 2, 2], timestamp=[0, 1, 0, 1], event=["a", "b", "a", "b"])


@pytest.mark.parametrize("case", range(1, 7))
def test_parsing_matches_r(case):
    text = r_value(f"str_subseq_parse_{case}", "input")
    expected = r_value(f"str_subseq_parse_{case}", "result")
    if expected.startswith("ERROR:"):
        with pytest.raises(ValueError) as refused:
            tx.seqefsub(_events(), str_subseq=[text])
        assert str(refused.value) == expected[len("ERROR:") :]
    else:
        assert " | ".join(tx.seqefsub(_events(), str_subseq=[text]).subseq) == expected


def test_a_single_string_is_one_subsequence():
    assert list(tx.seqefsub(_events(), str_subseq="(a)-(b)").subseq) == ["(a)-(b)"]
