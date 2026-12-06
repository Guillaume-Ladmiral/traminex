"""Controls for the scientific replay of the 27 November audit."""

from copy import deepcopy

import pytest

from scripts.check_audit_replay import check_cases, check_extras, compare, expected_quality


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("mvad/discrepancy", "return"), [-999.0, -999.0]),
        (("quality/weighted", "expected_R"), [-999.0] * 3),
        (("quality/weighted", "python"), [-999.0] * 3),
        (("extra/EMLT-zero-only",), {"sdev": [1.0]}),
        (("mvad/discrepancy", "return"), [[8.0, 8.0]]),
        (("mutation/aug", "after"), [-0.5, 1.0, 1.0]),
        (("ids",), ["q", "p"]),
        (("nan",), float("inf")),
        (("nan",), 0.0),
        (("ids",), [True, False]),
        (("new-record",), None),
    ],
)
def test_replay_rejects_scientific_corruption(path, value):
    expected = {
        "mvad/discrepancy": {"return": [8.0, 8.0]},
        "quality/weighted": {"expected_R": [0.41, 7.04, 0.001], "python": [0.40, 6.86, 0.002]},
        "extra/EMLT-zero-only": {"error": "LinAlgError: Eigenvalues did not converge"},
        "mutation/aug": {"after": [0.5, 2.0, 2.0]},
        "ids": ["p", "q"],
        "nan": float("nan"),
    }
    observed = deepcopy(expected)
    target = observed
    for name in path[:-1]:
        target = target[name]
    target[path[-1]] = value
    check_cases(expected, deepcopy(expected))
    with pytest.raises(ValueError, match=path[0]):
        check_cases(expected, observed)


def test_missing_record_is_reported():
    with pytest.raises(ValueError, match="tree"):
        compare({"tree": {"return": [2, 3]}}, {})


def test_ids_are_typed():
    with pytest.raises(ValueError):
        compare([1], [True])


def test_medoid_quality_recomputes_tail_and_ties():
    import numpy as np

    points = np.array([0.0, 1, 3, 7, 10, 16, 17, 19])
    distance = abs(points[:, None] - points)
    result = expected_quality(distance, np.ones(8))
    assert result["medoids_zero_based"] == [0, 2, 4, 6]
    assert result["global_medoid_zero_based"] == 3
    assert result["weighted_total"] == 51
    assert result["residual"] == 13
    assert result["expected_R"] == result["expected_weighted"]
    # F(3, 4) upper-tail probability from R's pf(..., lower.tail=FALSE).
    assert result["expected_R"][2] == pytest.approx(0.11092362178219965)


def test_emlt_refusal_and_success_are_separate_contracts():
    refusal = {"EMLT-zero-only": {"error": "LinAlgError: Eigenvalues did not converge"}}
    success = {"EMLT-zero-only": {"active": 9, "sdev": [1.3, 0.0]}}
    check_extras(refusal, refusal)
    check_extras(success, success)
    with pytest.raises(ValueError, match="EMLT-zero-only"):
        check_extras(refusal, success)
    with pytest.raises(ValueError, match="EMLT-zero-only"):
        check_extras(success, refusal)


@pytest.mark.parametrize("maximum", [-1e-14, 1e-3, float("nan"), float("inf")])
def test_difference_summary_bound_validates_sign_and_finiteness(maximum):
    expected = {"mvad/DHD/ref": {"return": {"maxabs": 2e-14, "shape": [3, 2]}}}
    with pytest.raises(ValueError, match="mvad/DHD/ref"):
        check_cases(expected, {"mvad/DHD/ref": {"return": {"maxabs": maximum, "shape": [3, 2]}}})


@pytest.mark.parametrize("name", ["r-fitted", "weights"])
def test_r_reference_column_preserves_its_dimensions(tmp_path, monkeypatch, name):
    from scripts import check_audit_replay as verifier

    reference = tmp_path / "reference"
    observed = tmp_path / "observed"
    reference.mkdir()
    observed.mkdir()
    monkeypatch.setattr(verifier, "TABLES", [name])
    monkeypatch.setattr(verifier, "R_LOGS", [])
    filename = name + ".tsv"
    for folder in (reference, observed):
        (folder / filename).write_text("2\n3\n")
    verifier._check_r(reference, observed)
    (observed / filename).write_text("2\t3\n")
    with pytest.raises(ValueError, match=filename):
        verifier._check_r(reference, observed)
