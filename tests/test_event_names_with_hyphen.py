"""Event names containing "-" keep their subsequence structure, correcting R (TX-INT-20261122-021).

R's seqentrans counts transitions by splitting the subsequence label on "-" (seqentrans.R:7-10),
and seqerules splits the label into its parts the same way. With an event named "full-time",
R gives (full-time) 2 transitions and (full-time)-(unemployed) 3, and seqerules stops with
"subscript out of bounds" (generator rows event_names_with_hyphen); traminex copied both
(seqerules raised KeyError '(full'). The counts and the rule parts now come from the mined
subsequence's own event chain: (full-time) is 1 transition of 1 event.
"""

from __future__ import annotations

from r_goldens_integrated_audit import r_numbers, r_texts, r_value

import traminex as tx


def _mined():
    events = tx.seqecreate(
        id=[1, 1, 2, 2, 3, 3],
        timestamp=[0, 1, 0, 1, 0, 2],
        event=["full-time", "unemployed"] * 3,
    )
    return tx.seqefsub(events, min_support=1)


def test_r_splits_the_event_name():
    assert r_numbers("event_names_with_hyphen", "ntrans").tolist() == [2, 3, 1]
    assert r_value("event_names_with_hyphen", "rules_error") == "subscript out of bounds"


def test_transitions_and_events_follow_the_structure():
    mined = _mined()
    assert list(mined.subseq) == r_texts("event_names_with_hyphen", "subseq")
    counted = tx.seqentrans(mined).data
    assert counted["ntrans"].tolist() == [1, 2, 1]
    assert counted["nevent"].tolist() == [1, 2, 1]


def test_rules_split_at_transitions():
    rules = tx.seqerules(_mined())
    assert rules["Rules"].tolist() == ["(full-time) => (unemployed)"]
