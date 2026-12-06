"""A long hexadecimal number reads as its exact value (TX-INT-20261122-039).

R's ``as.numeric`` accepts C99 hexadecimal text, and traminex orders states by numeric
value when every state is an R number (owner decision of 2026-10-19). ``"0x1"`` followed
by 256 hexadecimal zeros and ``"p-1024"`` is 16**256 * 2**-1024 = 1 exactly, but traminex
converted the 257-digit mantissa to a float before scaling it, overflowed and read infinity,
so ``seqdef`` ordered "2" before it. R's own reader returns 0 for that text (and 2 for the
same mantissa with ``p-1023``): the expected values are the exact arithmetic, with R's
output from ``make_goldens_integrated_audit_fixes.R`` where it agrees.
"""

from __future__ import annotations

import math

import pytest
from r_goldens_integrated_audit import r_numbers

from traminex import seqdef
from traminex._categorical_order import r_string_to_double

ONE = "0x1" + "0" * 256 + "p-1024"
TWO = "0x1" + "0" * 256 + "p-1023"


@pytest.mark.parametrize(
    "text,value",
    [
        (ONE, 1.0),
        ("-" + ONE, -1.0),
        (TWO, 2.0),
        ("0x0.8p1", 1.0),
        ("0x1p-1080", 0.0),  # below half the smallest subnormal: rounds to zero
        ("0x1p-1074", 5e-324),  # the smallest subnormal itself
        ("0x1p1100", math.inf),
        ("0x0p99999", 0.0),
    ],
)
def test_hexadecimal_text_reads_as_its_exact_value(text, value):
    assert r_string_to_double(text) == value


def test_r_fails_only_on_the_long_mantissa_with_the_lower_exponent():
    r_one, r_two, *r_rest = r_numbers("hex_state_text", "values")
    assert r_one == 0.0  # R's reader; the exact value is 1
    assert [r_two, *r_rest] == [
        r_string_to_double(text) for text in (TWO, "0x0.8p1", "0x1p-1080", "0x1p1100")
    ]


def test_seqdef_orders_a_long_hexadecimal_state_by_its_value():
    assert list(seqdef([[ONE, "2"], ["2", ONE]]).alphabet) == [ONE, "2"]


def test_a_huge_exponent_does_not_build_a_huge_integer():
    assert r_string_to_double("0x1p-99999999999") == 0.0
    assert r_string_to_double("0x1p99999999999") == math.inf
    # An exponent longer than Python's int() digit limit reads as R reads it.
    assert r_string_to_double("0x1p" + "9" * 5000) == math.inf
    assert r_string_to_double("0x1p-" + "9" * 5000) == 0.0
