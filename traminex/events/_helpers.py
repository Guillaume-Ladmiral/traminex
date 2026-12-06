"""Non-R event convenience helpers (no TraMineR equivalent).

These traminex-only helpers (``events_transition_matrix`` /
``events_transition_degrees``, ``frequent_events`` / ``frequent_ngrams`` /
``frequent_event_pairs`` / ``frequent_event_pairs_timegap``,
``events_to_state_sequences`` and the flat :class:`EventSequence` container)
provide lightweight exploratory tools that have no R counterpart. The faithful,
R-parity event-mining surface (``seqeconstraint`` / ``seqefsub`` / ``seqeapplysub``
/ ``seqerules`` / ``seqecmpgroup`` / ``seqedist`` / ``seqentrans``) lives in
:mod:`traminex.events._mining` on the ported C++ engine
(:mod:`traminex.events._engine`).
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from numbers import Real
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

from .._categorical_order import r_character_order, r_character_rank, r_seqstatl_order
from .._readonly import _ReadOnlyList
from ..sequences import STSList, _require_stslist, _weight_sum_dtype


def _sort_by_count_then_collation(items: list) -> None:
    """Sort ``(label or labels, count, ...)`` records by count, ties in R's collation.

    The helpers ordered tied labels by code point (B before a and b), while
    seqecreate's event dictionary uses R's collation (a, b, B) (reviewer item G8-06).
    """
    labels = sorted(
        {label for z in items for label in ((z[0],) if isinstance(z[0], str) else z[0])}
    )
    rank = r_character_rank(labels)

    def key(z):
        first = z[0]
        return (-z[1], (rank[first],) if isinstance(first, str) else tuple(rank[x] for x in first))

    items.sort(key=key)


def _events_by_id_preserve_ties(
    events: "EventSequence",
) -> Dict[str, List[Tuple[float, str]]]:
    """Group events per id, ordering by time and preserving original order on ties."""
    by_id: Dict[str, List[Tuple[float, int, str]]] = {}
    for pos, (pid, t, lab) in enumerate(zip(events.id, events.time, events.label)):
        by_id.setdefault(pid, []).append((float(t), pos, lab))
    grouped: Dict[str, List[Tuple[float, str]]] = {}
    for pid, items in by_id.items():
        items.sort(key=lambda item: (item[0], item[1]))
        grouped[pid] = [(t, lab) for t, _, lab in items]
    return grouped


def frequent_events(events: "EventSequence", min_support: int = 1) -> List[Tuple[str, int, float]]:
    """Count event labels across all ids.

    Returns a list of (label, count, support_fraction) sorted by count desc.
    ``support_fraction``'s denominator is the total number of event rows,
    which differs from the pair-based denominators of
    :func:`frequent_event_pairs` and :func:`frequent_event_pairs_timegap`.
    """
    _require_event_sequence(events)
    counts: Dict[str, int] = {}
    for lab in events.label:
        counts[lab] = counts.get(lab, 0) + 1
    total = len(events.label)
    out: List[Tuple[str, int, float]] = []
    for k, v in counts.items():
        if v >= min_support:
            out.append((k, int(v), (float(v) / float(total)) if total > 0 else 0.0))
    _sort_by_count_then_collation(out)
    return out


def events_transition_matrix(
    events: "EventSequence",
    normalize: bool = False,
    id_weights: Mapping[str, float] | None = None,
) -> Tuple[List[str], np.ndarray]:
    """Build adjacency matrix of event label transitions (ordered pairs within id).

    Returns (labels, M) where M[i,j] counts transitions from labels[i] -> labels[j].
    If normalize=True, row-normalizes to probabilities. An absolute count
    above the float64 range is reported as positive infinity.
    If id_weights provided, transitions from an id are weighted accordingly.
    An id without an entry defaults to weight 1 and unmatched entries are
    inert (reusable mappings) -- mind typos, which silently default.
    """
    labs, M = _event_transition_counts(events, id_weights)
    if normalize:
        row = M.sum(axis=1, keepdims=True)
        np.divide(M, row, out=M, where=row > 0)
    with np.errstate(over="ignore"):
        return labs, M.astype(float, copy=False)


def _event_transition_counts(
    events: "EventSequence", id_weights: Mapping[str, float] | None
) -> Tuple[List[str], np.ndarray]:
    _require_event_sequence(events)
    weights = _validate_id_weights(id_weights)
    labs = r_character_order(sorted(set(events.label)))  # seqecreate's order (G8-06)
    idx = {lab: i for i, lab in enumerate(labs)}
    K = len(labs)
    # At most one transition per event row; this bounds both a cell and the grand total.
    weight_values = np.fromiter(weights.values(), dtype=float) if weights else None
    M = np.zeros((K, K), dtype=_weight_sum_dtype(weight_values, len(events.id)))
    by_id = _events_by_id_preserve_ties(events)
    for pid, items in by_id.items():
        w = 1.0 if weights is None else weights.get(pid, 1.0)
        labs_seq = [lab for _, lab in items]
        for a, b in zip(labs_seq[:-1], labs_seq[1:]):
            M[idx[a], idx[b]] += w
    return labs, M


def _require_event_sequence(events: object) -> None:
    """Refuse input without flat event views before an attribute is read (TX-REP-20261018-001).

    The helpers read the flat ``id``, ``time`` and ``label`` views that an
    :class:`EventSequence` and a ``SeqElist`` (from ``seqecreate``) both expose.
    """
    if not all(hasattr(events, view) for view in ("id", "time", "label")):
        raise TypeError(
            "events must be an EventSequence or a SeqElist (flat id, time and label views)"
        )


@dataclass
class EventSequence:
    id: List[str]
    time: np.ndarray  # per-event times
    label: List[str]  # per-event labels

    def __getattribute__(self, name: str):
        value = super().__getattribute__(name)
        if name in ("id", "label", "time") and self.__dict__.get("_validated"):
            # Accessors return detached snapshots even for pre-snapshot pickles.
            # Base list methods and ndarray flags can bypass subclass guards.
            return _read_only_time(value) if name == "time" else _ReadOnlyList(value)
        return value

    def __post_init__(self) -> None:
        """Validate and defensively normalize the three parallel event vectors."""
        normalized = _validate_event_vectors(self.id, self.time, self.label)
        for name, value in zip(("id", "time", "label"), normalized):
            object.__setattr__(self, name, value)
        object.__setattr__(self, "_validated", True)

    def __setattr__(self, name: str, value: object) -> None:
        """Re-validate the triple on every post-construction field assignment.

        Without this, mutating one vector after construction silently restores
        the truncated-``zip`` behavior the constructor validation prevents.
        """
        if name in ("id", "time", "label") and self.__dict__.get("_validated"):
            candidate = {"id": self.id, "time": self.time, "label": self.label}
            candidate[name] = value
            normalized = _validate_event_vectors(
                candidate["id"], candidate["time"], candidate["label"]
            )
            for field_name, field_value in zip(("id", "time", "label"), normalized):
                object.__setattr__(self, field_name, field_value)
            return
        object.__setattr__(self, name, value)


def _read_only_time(values: np.ndarray) -> np.ndarray:
    """Detach the public time vector so changing a view's flags cannot alter events."""
    times = values.copy()
    times.flags.writeable = False
    return times


def _validate_event_vectors(
    id_values: object,
    time_values: object,
    label_values: object,
) -> tuple[List[str], np.ndarray, List[str]]:
    """Validate and normalize the (id, time, label) triple as one unit."""
    normalized_id = _validate_string_vector(id_values, name="id")
    normalized_label = _validate_string_vector(label_values, name="label")

    raw_time = np.asarray(time_values)
    if raw_time.ndim != 1:
        raise ValueError("time must be one-dimensional")
    if any(
        isinstance(value, (bool, np.bool_)) or not isinstance(value, Real) for value in raw_time
    ):
        raise TypeError("time must contain numeric values")
    normalized_time = np.asarray([float(value) for value in raw_time], dtype=float)
    if not np.all(np.isfinite(normalized_time)):
        raise ValueError("time must contain only finite values")
    # ``EventSequence.__setattr__`` re-validates on assignment, but an in-place
    # write went straight past it: ``e.time[1] = nan`` left the object holding a
    # value this very check rejects (cycle-10 N-19). This array is already a
    # fresh copy built from the comprehension above, so freezing it constrains
    # only the stored vector, never the caller's argument. Reassignment stays
    # the supported way to change it.
    normalized_time.flags.writeable = False

    if not (len(normalized_id) == len(normalized_time) == len(normalized_label)):
        raise ValueError("id, time, and label must have the same length")
    return normalized_id, normalized_time, normalized_label


def _validate_string_vector(value: object, *, name: str) -> List[str]:
    """Return a defensive, read-only list copy of a non-string iterable of strings."""
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        raise TypeError(f"{name} must be a collection of strings")
    try:
        normalized = list(value)
    except TypeError as exc:
        raise TypeError(f"{name} must be a collection of strings") from exc
    if any(not isinstance(item, str) for item in normalized):
        raise TypeError(f"{name} must be a collection of strings")
    # Frozen for the same reason as ``time`` (cycle-10 N-19): an in-place
    # ``append`` or item write would bypass the triple validation (S5-05).
    return _ReadOnlyList(normalized)


def _validate_id_weights(
    id_weights: Mapping[str, float] | None,
) -> Optional[Dict[str, float]]:
    """Validate every supplied id weight before transition calculation.

    Keys need not be observed ids: an id without an entry defaults to weight
    1 and an unmatched entry is inert, so one weights mapping can serve
    several datasets (pinned by the event-sequence contract tests). Mind
    typos: a misspelled id silently leaves its transitions at weight 1.
    """
    if id_weights is None:
        return None
    if not isinstance(id_weights, Mapping):
        raise TypeError("id_weights must be a mapping")

    normalized: Dict[str, float] = {}
    for pid, value in id_weights.items():
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"id_weights[{pid!r}] must be a real number")
        numeric = float(value)
        if not np.isfinite(numeric):
            raise ValueError(f"id_weights[{pid!r}] must be finite")
        if numeric < 0:
            raise ValueError(f"id_weights[{pid!r}] must be non-negative")
        normalized[pid] = numeric
    return normalized


def events_to_state_sequences(
    events: EventSequence,
    *,
    states: Optional[List[str]] = None,
    time_grid: Optional[np.ndarray] = None,
    fill: str = "_",
    align_missing: bool = False,
) -> STSList:
    """Convert event sequences to regular state sequences (simple spells-to-grid).

    - If time_grid is None, builds an integer-step grid from ``floor(min time)``
      to ``ceil(max time)``, so a state entered at a fractional time is still
      represented at the following grid point.
    - Each subject is in the last seen event label until the next event; starts with fill.
      ``time_grid`` may be in any order (each time gets the state valid at that time)
      but must not contain missing values.
    - Rows are ordered by sorted id (the pinned contract); note the counting
      helpers group by first appearance instead.
    - Without ``states``, the alphabet is R's ``seqdef`` order of the grid's states
      (numbers by value, R's collation otherwise; owner decision of 2026-10-19).
    """
    _require_event_sequence(events)
    ids = sorted(set(events.id))
    # Build per-id event lists
    per = _events_by_id_preserve_ties(events)
    # Determine global time grid
    if time_grid is None:
        if len(events.time) == 0:
            grid = np.empty(0, dtype=float)
        else:
            tmin = math.floor(min(events.time))
            tmax = math.ceil(max(events.time))
            grid = np.arange(tmin, tmax + 1)
    else:
        grid = np.asarray(time_grid)
        if pd.isna(grid).any():
            raise ValueError("time_grid must not contain missing values")
    L = len(grid)
    rows: list[list[str]] = []
    for pid in ids:
        ev = per.get(pid, [])
        # The state of the last event at or before each grid time, in any grid order;
        # a forward-only cursor misread an unsorted grid (TX-INT-20261122-020).
        times = np.asarray([time for time, _ in ev], dtype=float)
        last = np.searchsorted(times, np.asarray(grid, dtype=float), side="right") - 1
        rows.append([ev[position][1] if position >= 0 else fill for position in last])
    matrix = np.asarray(rows, dtype=object).reshape(len(rows), L)
    # Create STSList via seqdef-like process
    observed_states = [str(s) for s in pd.unique(matrix.ravel(order="C").astype(str)).tolist()]
    if states is None:
        # R's seqdef order of the grid's states (owner decision D2 of 2026-10-19).
        all_states = r_seqstatl_order(observed_states)
    else:
        all_states = list(states)
        if fill in observed_states and fill not in all_states:
            all_states.append(fill)
        unknown = [state for state in observed_states if state not in all_states]
        if unknown:
            raise ValueError(f"states does not include observed states: {unknown}")
    # If aligning missing, ensure the fill symbol is part of the alphabet
    if align_missing and fill not in all_states:
        all_states = list(all_states) + [fill]
    code = {s: i for i, s in enumerate(all_states)}
    if matrix.size == 0:
        mat = np.empty(matrix.shape, dtype=int)
    else:
        mat = np.vectorize(code.__getitem__, otypes=[int])(matrix.astype(str))
    if align_missing:
        nr_code = code.get(fill, None)
        return STSList(
            data=mat,
            alphabet=list(all_states),
            nr=fill,
            nr_code=nr_code,
            ids=list(ids),
        )
    return STSList(data=mat, alphabet=list(all_states), ids=list(ids))


@_require_stslist
def frequent_ngrams(
    x: STSList, n: int = 2, min_support: int = 1
) -> List[Tuple[Tuple[str, ...], int, float]]:
    """Count contiguous state n-grams across all sequences.

    **traminex-only extension -- no TraMineR counterpart.** This docstring is
    the contract; it is pinned by ``tests/test_patterns_contract.py`` with
    hand-computed expectations. It consumes an :class:`STSList` (state
    sequences), not an :class:`EventSequence`; it stays exported from
    ``traminex.events`` for compatibility with the frozen 226-name API.

    Contract
    --------
    Every window ``row[t:t+n]`` of every sequence contributes one occurrence.
    ``support_fraction`` is ``count / (nseq * (seqlen - n + 1))``, the total
    number of window positions. An n-gram is returned when its count is
    ``>= min_support`` (an inclusive floor); results are sorted by count
    descending, ties broken by the n-gram ascending.

    ``n <= 0`` or ``n > seqlen`` returns an empty list rather than raising.

    As in :func:`traminex.patterns.frequent_subsequences`, the void padding of
    a ragged object counts as an ordinary state and the denominator uses the
    full matrix width.
    """
    if n <= 0 or n > x.seqlen:
        return []
    counts: dict[Tuple[int, ...], int] = {}
    for row in x.data:
        for t in range(0, x.seqlen - n + 1):
            gram = tuple(int(v) for v in row[t : t + n])
            counts[gram] = counts.get(gram, 0) + 1
    total_positions = x.nseq * (x.seqlen - n + 1)
    items: List[Tuple[Tuple[str, ...], int, float]] = []
    for k, v in counts.items():
        if v >= min_support:
            items.append(
                (tuple(x._state_for_code(i) for i in k), int(v), float(v) / float(total_positions))
            )
    _sort_by_count_then_collation(items)
    return items


def frequent_event_pairs(
    events: EventSequence, min_support: int = 1
) -> List[Tuple[Tuple[str, str], int, float]]:
    """Count ordered adjacent event label pairs per id.

    For each id, sort events by time and count consecutive label pairs (lab_t, lab_{t+1}).
    Returns a list of (pair, count, support_fraction) sorted by count desc.
    ``support_fraction``'s denominator is the total number of consecutive
    pairs, which differs from :func:`frequent_events` (event rows) and
    :func:`frequent_event_pairs_timegap` (gap-bounded ordered pairs).
    """
    _require_event_sequence(events)
    # build per-id sorted labels
    by_id = _events_by_id_preserve_ties(events)
    total_pairs = 0
    counts: Dict[Tuple[str, str], int] = {}
    for pid, items in by_id.items():
        labs = [lab for _, lab in items]
        for a, b in zip(labs[:-1], labs[1:]):
            counts[(a, b)] = counts.get((a, b), 0) + 1
            total_pairs += 1
    out: List[Tuple[Tuple[str, str], int, float]] = []
    for k, v in counts.items():
        if v >= min_support:
            out.append((k, int(v), (float(v) / float(total_pairs)) if total_pairs > 0 else 0.0))
    _sort_by_count_then_collation(out)
    return out


def events_transition_degrees(
    events: EventSequence,
    normalize: bool = False,
    id_weights: Mapping[str, float] | None = None,
) -> Tuple[List[str], np.ndarray, np.ndarray]:
    """Compute in/out degrees from event transition matrix.

    Returns (labels, indegree, outdegree). If normalize=True, divides by total transitions.
    If id_weights provided, weights apply to transitions from an id.
    """
    labs, M = _event_transition_counts(events, id_weights)
    indeg = M.sum(axis=0)
    outdeg = M.sum(axis=1)
    if normalize:
        total = outdeg.sum()
        if total > 0:
            indeg /= total
            outdeg /= total
    with np.errstate(over="ignore"):
        return labs, indeg.astype(float, copy=False), outdeg.astype(float, copy=False)


def frequent_event_pairs_timegap(
    events: EventSequence, max_gap: int, min_support: int = 1
) -> List[Tuple[Tuple[str, str], int, float]]:
    """Count ordered event pairs per id with time gap <= max_gap.

    Returns (pair, count, support_fraction) sorted by count desc.
    ``support_fraction``'s denominator is the total number of ordered pairs
    within ``max_gap`` -- it grows with ``max_gap`` and is not comparable to
    the denominators of :func:`frequent_events` (event rows) or
    :func:`frequent_event_pairs` (consecutive pairs only).
    """
    _require_event_sequence(events)
    if not isinstance(max_gap, Real) or not (max_gap >= 0):  # NaN fails too (G8-07)
        raise ValueError("max_gap must be a non-negative number")
    by_id = _events_by_id_preserve_ties(events)
    total = 0
    counts: Dict[Tuple[str, str], int] = {}
    for pid, items in by_id.items():
        for i in range(len(items) - 1):
            t1, a = items[i]
            for j in range(i + 1, len(items)):
                t2, b = items[j]
                if t2 - t1 <= max_gap:
                    counts[(a, b)] = counts.get((a, b), 0) + 1
                    total += 1
                else:
                    break
    out: List[Tuple[Tuple[str, str], int, float]] = []
    for k, v in counts.items():
        if v >= min_support:
            out.append((k, int(v), (float(v) / float(total)) if total > 0 else 0.0))
    _sort_by_count_then_collation(out)
    return out
