"""frequent_subsequences checks its arguments before mining (reviewer item G2-11).

``max_len`` of 0 or below returned nothing silently, ``max_len=2.0`` raised a TypeError,
``True`` and 2.5 passed as numbers, a negative ``min_support`` was accepted, and an unknown
``support_type`` was refused only after the whole mining pass. Both counts are now whole
numbers (an integral float such as 2.0 is accepted), ``max_len`` is at least 1,
``min_support`` is not negative, and ``support_type`` is checked first. Sequence weights are
not used; the docstring now says so. traminex-only function: the contract is its docstring.
"""

from __future__ import annotations

import pytest

import traminex as tx
from traminex.patterns import frequent_subsequences

_X = tx.seqdef([list("ABAB"), list("AABB")])


class _Unmined:
    """An object whose data must not be read before the arguments are checked."""

    nseq, seqlen = 2, 4

    @property
    def data(self):
        raise AssertionError("mined before checking the arguments")


def test_support_type_is_checked_before_mining():
    with pytest.raises(ValueError, match="support_type must be 'occurrences' or 'sequences'"):
        frequent_subsequences(_Unmined(), support_type="bogus")


@pytest.mark.parametrize("max_len", [0, -1])
def test_max_len_below_one_is_refused(max_len):
    with pytest.raises(ValueError, match="max_len must be at least 1"):
        frequent_subsequences(_X, max_len=max_len)


def test_min_support_below_zero_is_refused():
    with pytest.raises(ValueError, match="min_support must not be negative"):
        frequent_subsequences(_X, min_support=-1)


@pytest.mark.parametrize("name", ["max_len", "min_support"])
def test_counts_are_whole_numbers(name):
    with pytest.raises(ValueError, match=f"{name} must be a whole number"):
        frequent_subsequences(_X, **{name: 2.5})
    with pytest.raises(TypeError, match=f"{name} must be a whole number"):
        frequent_subsequences(_X, **{name: True})
    assert frequent_subsequences(_X, **{name: 2.0}) == frequent_subsequences(_X, **{name: 2})


def test_weights_are_documented_as_unused():
    weighted = tx.seqdef([list("ABAB"), list("AABB")], weights=[1.0, 3.0])
    assert frequent_subsequences(weighted) == frequent_subsequences(_X)
    assert "weights are not used" in (frequent_subsequences.__doc__ or "")
