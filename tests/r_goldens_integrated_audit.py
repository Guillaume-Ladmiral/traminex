"""Reader for ``tests/r_goldens/integrated_audit_fixes.csv``.

The fixture is written by ``scripts/r_goldens/make_goldens_integrated_audit_fixes.R``
(R 4.6.2, TraMineR 2.2-14, TraMineRextras 0.6.9): what R does in the cases of the
2026-11-22 integrated audit's findings, one ``case,key,value`` record per observable.
Numbers are ``sprintf("%.17g")`` texts separated by spaces; text vectors are joined
with ``" ; "``, R's ``NA`` written ``NA``.
"""

from __future__ import annotations

import csv
from functools import lru_cache
from pathlib import Path

import numpy as np

FIXTURE = Path(__file__).with_name("r_goldens") / "integrated_audit_fixes.csv"


@lru_cache(maxsize=1)
def _records() -> dict[tuple[str, str], str]:
    with FIXTURE.open(encoding="utf-8", newline="") as stream:
        lines = [line for line in stream if not line.startswith("#")]
    reader = csv.DictReader(lines)
    return {(row["case"], row["key"]): row["value"] for row in reader}


def r_value(case: str, key: str) -> str:
    """R's recorded value, as text."""
    return _records()[(case, key)]


def r_numbers(case: str, key: str) -> np.ndarray:
    """R's recorded numbers (``NA`` as NaN)."""
    text = r_value(case, key)
    return np.array([np.nan if item == "NA" else float(item) for item in text.split()], dtype=float)


def r_matrix(case: str, key: str = "distances") -> np.ndarray:
    """A square matrix R wrote column by column (``as.vector``)."""
    values = r_numbers(case, key)
    size = int(round(len(values) ** 0.5))
    return values.reshape(size, size, order="F")


def r_texts(case: str, key: str) -> list[str | None]:
    """R's recorded text vector (``NA`` as None)."""
    return [None if item == "NA" else item for item in r_value(case, key).split(" ; ")]
