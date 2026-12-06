"""seqdecomp splits as R's strsplit does when the separator matches the empty string (TX-INT-20261122-011).

R's ``strsplit`` takes one character when the pattern matches the empty string at the
start of the remaining text, and the text before the match otherwise. traminex added the
empty text before each empty match, so ``seqdecomp(["A|B", "C"], sep="|")`` gained a
spurious leading empty state. Expected values: R's ``seqdecomp`` from
``make_goldens_integrated_audit_fixes.R``.
"""

from __future__ import annotations

import pytest
from r_goldens_integrated_audit import r_numbers, r_texts

from traminex import seqdecomp


@pytest.mark.parametrize("sep", ["|", "-?", "x*"])
def test_empty_matching_separators_split_as_r(sep):
    result = seqdecomp(["A|B", "C"], sep=sep)
    rows, columns = (int(value) for value in r_numbers(f"seqdecomp_sep_{sep}", "dim"))
    cells = r_texts(f"seqdecomp_sep_{sep}", "cells")
    expected = [cells[row * columns : (row + 1) * columns] for row in range(rows)]
    assert [list(row) for row in result.tolist()] == expected


def test_control_an_ordinary_separator_splits_as_r():
    rows, columns = (int(value) for value in r_numbers("seqdecomp_control_dash", "dim"))
    cells = r_texts("seqdecomp_control_dash", "cells")
    expected = [cells[row * columns : (row + 1) * columns] for row in range(rows)]
    assert [list(row) for row in seqdecomp(["A-B", "-C", "D-"], sep="-").tolist()] == expected


@pytest.mark.parametrize("sep", ["|", "-?"])
def test_seqdef_decompresses_with_the_same_rule(sep):
    # seqdef and seqformat decompress one-column data with R's strsplit too; re.split
    # added an empty first piece, so the alphabet gained an empty state and void cells
    # (new finding TX-FIX-20261122-003, the same cause as TX-INT-20261122-011).
    import numpy as np

    from traminex import alphabet, seqconc, seqdef

    result = seqdef(np.array([["A|B"], ["C"]], dtype=object), stsep=sep)
    assert list(alphabet(result)) == r_texts(f"seqdef_stsep_{sep}", "alphabet")
    assert list(seqconc(result)) == r_texts(f"seqdef_stsep_{sep}", "sequences")
