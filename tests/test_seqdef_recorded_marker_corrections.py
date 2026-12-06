"""Two seqdef marker corrections of R, recorded and pinned (TX-INT-20261122-065).

(a) With ``missing="99"``, R turns the "99" cells into the missing marker but leaves a
genuine NA cell as NA, which is no level of the factor (an invalid sequence object);
traminex makes it the missing marker too. (b) With ``left = gaps = "X"``, R lists X twice in
the alphabet, an invalid factor; traminex lists it once. Expected values: R's cells, levels
and alphabet from ``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

from r_goldens_integrated_audit import r_texts

import traminex as tx


def test_a_genuine_na_cell_becomes_the_missing_marker():
    r_cells = r_texts("seqdef_missing_code_with_na", "cells")
    assert r_cells[1] is None  # R keeps NA ...
    assert None not in r_texts("seqdef_missing_code_with_na", "levels")  # ... outside its levels
    result = tx.seqdef([["b", None, "a"], ["a", "99", "b"]], missing="99")
    assert result.to_strings() == ["b-*-a", "a-*-b"]


def test_a_state_shared_by_left_and_gaps_is_listed_once():
    r_alphabet = r_texts("seqdef_shared_policy_state", "alphabet")
    assert r_alphabet.count("X") == 2  # R's duplicated level
    result = tx.seqdef([[None, "A", None, "B"], ["A", "B", "A", "B"]], left="X", gaps="X")
    assert list(tx.alphabet(result)) == ["A", "B", "X"]
    assert [cell for row in result.to_strings() for cell in row.split("-")] == r_texts(
        "seqdef_shared_policy_state", "cells"
    )
