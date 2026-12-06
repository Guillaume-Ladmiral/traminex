"""Typed Python row identities must remain unambiguous when displayed as text.

One rule (TX-INT-20261122-002, -028, -072, reviewer item G2-04): IDs may not collide
as values, as R's text (``as.character``, which ``row.names<-`` applies) or as Python's
``str``. Live R 4.6.2 / TraMineR 2.2-14 refuses every R-text collision below in
``seqdef(id=)`` ("duplicate 'row.names' are not allowed"); the measurements are in run
traminex-fix-20261122T152121Z, probes ``p002_r_rowid_classes.R`` and
``p002_r_rowid_extra.R``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from traminex import (
    STS_to_SPELL,
    STSList,
    TSE_to_STS,
    seqdef,
    seqdef_from_long,
    seqformat,
    seqstart,
)
from traminex.stats_basic import _subset_seqtab_rows


def _build(ids, route):
    if route == "direct":
        return STSList(np.array([[0, 0], [1, 1]]), alphabet=["A", "B"], ids=ids)
    if route == "seqdef":
        return seqdef([["A", "A"], ["B", "B"]], id=ids)
    if route == "frame":
        return seqformat(pd.DataFrame([["A", "A"], ["B", "B"]], index=ids), from_="STS", to="STS")
    frame = pd.DataFrame({"id": ids, "time": [1, 1], "state": ["A", "B"]})
    return seqdef_from_long(frame)


@pytest.mark.parametrize("route", ["direct", "seqdef", "frame", "long"])
@pytest.mark.parametrize(
    "ids",
    [
        [1, "1"],
        [1.0, "1.0"],
        [True, "True"],
        [False, "False"],
        [np.inf, "inf"],
        ["x", "x"],
        [True, 1],
        [1, 1.0],
        # Collisions in R's text only (live R refuses each one):
        [1.0, "1"],
        [True, "TRUE"],
        [False, "FALSE"],
        [np.inf, "Inf"],
        [0.1 + 0.2, 0.3],
        [1.0, 1 + 2**-52],
        [1e15, 1e15 + 1],
        [100000.0, "1e+05"],
        [np.float64(1.0), "1"],
    ],
)
def test_constructors_refuse_colliding_row_identities(route, ids):
    with pytest.raises(ValueError, match="duplicate.*row.names|duplicate entries"):
        _build(ids, route)


@pytest.mark.parametrize("missing", [None, np.nan, pd.NA, pd.NaT])
@pytest.mark.parametrize("route", ["direct", "seqdef", "frame"])
def test_all_state_sequence_constructors_refuse_missing_ids(route, missing):
    with pytest.raises(ValueError, match="missing.*row.names"):
        _build([missing, "case"], route)


@pytest.mark.parametrize(
    "ids",
    [
        [1, "01"],
        [100000, "1e+05"],
        [1.5, "1.50"],
        [np.inf, -np.inf],
        ["True", "TRUE"],
        ["", "case"],
        ["NA", "nan"],
        [2**53, 2**53 + 1],
        [("a", 1), ("a", 2)],
    ],
)
@pytest.mark.parametrize("route", ["direct", "seqdef"])
def test_valid_typed_ids_keep_their_values_types_and_order(ids, route):
    result = _build(ids, route)
    assert result.ids == ids
    assert [type(value) for value in result.ids] == [type(value) for value in ids]


def test_reassignment_cannot_bypass_identity_validation_and_does_not_alias():
    result = _build(["a", "b"], "direct")
    for bad in ([1, "1"], [None, "b"], ["a", "a"]):
        with pytest.raises(ValueError, match="row.names"):
            result.ids = bad
        assert result.ids == ["a", "b"]
    supplied = ["z", 7]
    result.ids = supplied
    supplied[0] = "changed"
    assert result.ids == ["z", 7]


def test_conversion_and_reordered_selection_preserve_id_weight_and_state_alignment():
    source = seqdef([["A", "A"], ["B", "B"]], id=["person", 7], weights=[0.25, 2.5])
    for result in (
        source.copy(),
        seqdef(source, weights=source.weights),
        seqstart(source, [1, 1], [1, 1]),
    ):
        assert result.ids == ["person", 7]
        assert result.to_strings() == ["A-A", "B-B"]
        np.testing.assert_array_equal(result.weights, [0.25, 2.5])
    subset = _subset_seqtab_rows(source, [1, 0])
    assert subset.ids == [7, "person"]
    np.testing.assert_array_equal(subset.weights, [2.5, 0.25])
    assert subset.to_strings() == ["B-B", "A-A"]
    spells = STS_to_SPELL(subset)
    assert spells["id"].tolist() == [7, "person"]
    assert spells["states"].tolist() == ["B", "A"]


def test_tse_ignores_missing_id_without_changing_the_literal_na_person():
    frame = pd.DataFrame(
        {
            "id": [pd.NA, "q", "<NA>", "q", "p", "<NA>"],
            "time": [0, 2, 1, 0, 1, 3],
            "event": ["Z", "B", "C", "A", None, "D"],
        }
    )

    result = TSE_to_STS(frame, tmax=5)

    assert result.ids == ["q", "<NA>", "p"]
    assert result.to_strings() == [
        "A-A-B.A-B.A-B.A",
        "None-C-C-C.D-C.D",
        "None-None-None-None-None",
    ]
    assert "Z" not in result.alphabet


def test_repeated_rank_selection_retains_rows_weights_and_unique_display_ids():
    source = seqdef([["A", "A"], ["B", "B"], ["A", "B"]], id=["p", "p.1", 7])
    source.weights = [0.5, 2, 3]
    selected = _subset_seqtab_rows(source, [0, 0, 1, 2, 2])
    assert selected.ids == ["p", "p.2", "p.1", 7, "7.1"]
    assert selected.to_strings() == ["A-A", "A-A", "B-B", "A-B", "A-B"]
    np.testing.assert_array_equal(selected.weights, [0.5, 0.5, 2, 3, 3])
    assert source.ids == ["p", "p.1", 7]


def test_r_text_collision_message_names_both_ids():
    with pytest.raises(ValueError, match=r"1\.0 and '1' are both '1' in R's as.character"):
        seqdef([["A", "A"], ["B", "B"]], id=[1.0, "1"])


def test_numpy_scalar_ids_become_the_equal_python_scalars():
    values = [np.int64(3), np.float64(2.5), np.bool_(True), np.str_("p")]
    result = seqdef([["A"], ["B"], ["A"], ["B"]], id=values)
    assert result.ids == [3, 2.5, True, "p"]
    assert [type(value) for value in result.ids] == [int, float, bool, str]
    result.ids = np.array([7, 8, 9, 10])
    assert [type(value) for value in result.ids] == [int, int, int, int]


def test_spell_to_sts_ids_are_python_integers_and_serialize():
    import json

    spell = pd.DataFrame(
        {"id": [1, 1, 2], "begin": [1, 2, 1], "end": [1, 3, 3], "states": ["A", "B", "B"]}
    )
    result = seqformat(spell, from_="SPELL", to="STS", process=False)
    assert result.ids == [1, 2]
    assert [type(value) for value in result.ids] == [int, int]
    assert json.loads(json.dumps(result.ids)) == [1, 2]


@pytest.mark.parametrize("to", ["SPELL", "STS"])
def test_seqformat_refuses_duplicate_row_labels_where_r_renames_them(to):
    # R's seqformat keeps the duplicates in STS output and makes the second person
    # "a.1" in SPELL output (make.unique); traminex applies its constructor rule.
    frame = pd.DataFrame([["A", "B"], ["B", "B"]], index=["a", "a"])
    with pytest.raises(ValueError, match="duplicate 'row.names' are not allowed"):
        seqformat(frame, from_="STS", to=to)


def test_repeated_selection_suffixes_avoid_r_text_collisions():
    # A suffix chosen against Python text alone would be "0.3", which is the R text
    # of 0.1 + 0.2 and so a collision the constructor refuses.
    source = seqdef([["A"], ["B"], ["A"], ["B"]], id=[0, "0.1", "0.2", 0.1 + 0.2])
    selected = _subset_seqtab_rows(source, [0, 0, 1, 2, 3])
    assert selected.ids == [0, "0.4", "0.1", "0.2", 0.1 + 0.2]


@pytest.mark.parametrize("builder", ["seqformat-spell", "seqformat-sts", "seqdef"])
def test_unlabelled_one_column_input_takes_rs_decompression_row_names(builder):
    # R's seqdecomp names the rows "[1]", "[2]", ... when the input has none
    # (seqdecomp.R:23-26), so seqformat and seqdef of a one-column matrix label them so.
    data = np.array([["A-B"], ["A"]], dtype=object)
    if builder == "seqformat-spell":
        assert seqformat(data, from_="STS", to="SPELL")["id"].tolist() == ["[1]", "[1]", "[2]"]
    elif builder == "seqformat-sts":
        assert seqformat(data, from_="STS", to="STS").ids == ["[1]", "[2]"]
    else:
        assert seqdef(data).ids == ["[1]", "[2]"]


def test_labelled_one_column_input_keeps_its_row_labels():
    frame = pd.DataFrame({"a": ["A-B", "A"]}, index=["p", "q"])
    assert seqformat(frame, from_="STS", to="SPELL")["id"].tolist() == ["p", "p", "q"]
    assert seqdef(frame).ids == ["p", "q"]


@pytest.mark.parametrize("edit", ["item", "slice", "append", "extend"])
def test_row_identity_refusal_preserves_all_people_and_observations(edit):
    from traminex import toPersonPeriod

    sequence = _build(["p", "q"], "seqdef")
    ids = sequence.ids
    if edit == "extend":
        with pytest.raises(ValueError, match="length"):
            sequence.ids += ["r"]
    else:
        with pytest.raises(TypeError, match="read-only"):
            if edit == "item":
                ids[1] = "p"
            elif edit == "slice":
                ids[:] = ["p", "p"]
            else:
                ids.append("r")
    assert ids == sequence.ids == ["p", "q"]
    spells = STS_to_SPELL(sequence)
    assert spells[["id", "states"]].values.tolist() == [["p", "A"], ["q", "B"]]
    restored = seqformat(spells, from_="SPELL", to="STS", process=False)
    assert restored.ids == ["p", "q"] and restored.to_strings() == ["A-A", "B-B"]
    period = toPersonPeriod(sequence)
    assert period[["id", "state"]].values.tolist() == [
        ["p", "A"],
        ["p", "A"],
        ["q", "B"],
        ["q", "B"],
    ]


@pytest.mark.parametrize(
    "edit, arguments",
    [
        (list.__setitem__, (1, "p")),
        (list.__setitem__, (slice(None), ["p", "p"])),
        (list.append, ("r",)),
        (list.extend, (["r", "s"],)),
        (list.__imul__, (2,)),
    ],
)
def test_unbound_list_operations_cannot_change_stored_identities(edit, arguments):
    from traminex import toPersonPeriod

    x = _build(["p", "q"], "seqdef")
    detached = x.ids
    edit(detached, *arguments)
    assert x.ids == ["p", "q"]
    assert STS_to_SPELL(x)["id"].tolist() == ["p", "q"]
    assert toPersonPeriod(x)["id"].tolist() == ["p", "p", "q", "q"]
