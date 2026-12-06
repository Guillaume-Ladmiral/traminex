"""Check the retained 2026-11-27 numerical audit or the repaired candidate replay.

Run with the original sealed audit directory and a freshly generated result directory.
The candidate additionally supplies emlt-support.json from replay_audit_candidate.py.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import itertools
import json
import math
import re
from decimal import Decimal, localcontext
from pathlib import Path

import numpy as np
from scipy.special import betainc

MANIFEST = "d00aa1e5ebbd7e5eb483ec56128e9616b72a26d400f7ae6c72fca24505f69eba"
OUTPUTS = ("cases.json", "extras-independent.json", "format-stochastic.json", "mass-sweep.json")
TABLES = (
    "alphabet",
    "mvad-group",
    "mvad",
    "weights",
    "r-HAM",
    "r-LCS",
    "r-OM",
    "r-DHD",
    "r-freq",
    "r-cost",
    "r-trate",
    "r-fitted",
)
R_LOGS = ("mvad", "zero-emlt", "separator-tilde", "void-sep")


def _unique_fields(pairs):
    fields = dict(pairs)
    if len(pairs) != len(fields):
        raise ValueError("duplicate JSON field in numerical evidence")
    return fields


def read_json(path):
    return json.loads(path.read_text(), object_pairs_hook=_unique_fields)


def authenticate(reference, files):
    manifest = (reference / "SHA256SUMS").read_bytes()
    if hashlib.sha256(manifest).hexdigest() != MANIFEST:
        raise ValueError("unknown audit SHA256SUMS")
    hashes = dict(reversed(line.split("  ", 1)) for line in manifest.decode().splitlines())
    for name in files:
        if hashlib.sha256((reference / name).read_bytes()).hexdigest() != hashes[name]:
            raise ValueError(f"{name}: wrong reference digest")


def _mismatch(path, expected, actual):
    raise ValueError(f"{path}: expected {expected!r}, observed {actual!r}")


def _keys(expected, actual, path):
    if not isinstance(actual, dict):
        _mismatch(path, "object", type(actual).__name__)
    missing = expected.keys() - actual.keys()
    extra = actual.keys() - expected.keys()
    if missing or extra:
        raise ValueError(f"{path}: missing {sorted(missing)}, extra {sorted(extra)}")


def compare(expected, actual, path="record", *, abs_tol=1e-14, rel_tol=1e-13):
    """Compare the full typed, ordered content. JSON object field order has no semantics."""
    if type(expected) is not type(actual):
        _mismatch(path, type(expected).__name__, type(actual).__name__)
    if isinstance(expected, dict):
        _keys(expected, actual, path)
        for key in expected:
            compare(expected[key], actual[key], f"{path}.{key}", abs_tol=abs_tol, rel_tol=rel_tol)
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            _mismatch(f"{path}.length", len(expected), len(actual))
        for i, (left, right) in enumerate(zip(expected, actual)):
            compare(left, right, f"{path}[{i}]", abs_tol=abs_tol, rel_tol=rel_tol)
    elif isinstance(expected, float):
        if math.isnan(expected) and math.isnan(actual):
            return
        if not math.isclose(expected, actual, rel_tol=rel_tol, abs_tol=abs_tol):
            _mismatch(path, expected, actual)
    elif expected != actual:
        _mismatch(path, expected, actual)


def expected_quality(distance, raw_weights):
    """Use equal-mass consecutive bins, with cases split at bin boundaries."""
    n = len(raw_weights)
    weights = n * raw_weights / sum(raw_weights)
    end = weights.cumsum()
    start = end - weights
    medoid = int(np.argmin(weights @ distance))
    weighted_total = float(weights @ distance[:, medoid])
    raw_total = int(sum(distance[:, medoid]))
    residual = 0.0
    medoids = []
    for i in range(4):
        mass = np.maximum(0.0, np.minimum(end, (i + 1) * n / 4) - np.maximum(start, i * n / 4))
        candidates = np.flatnonzero(mass > 1e-12)
        costs = mass @ distance[:, candidates]
        best = np.argmin(costs)
        medoids.append(int(candidates[best]))
        residual += float(costs[best])

    def fit(total):
        gain = total - residual
        r2 = gain / total
        f = (n - 4) * gain / (3 * residual)
        # F upper tail through the regularized incomplete beta, independently of scipy.stats.f.
        tail = betainc((n - 4) / 2, 1.5, (n - 4) / (n - 4 + 3 * f))
        return [r2, f, float(tail)]

    return {
        "global_medoid_zero_based": medoid,
        "medoids_zero_based": medoids,
        "python_medoids": medoids,
        "residual": residual,
        "weighted_total": weighted_total,
        "unweighted_total": raw_total,
        "expected_weighted": fit(weighted_total),
        "expected_R": fit(raw_total),
        "python": fit(weighted_total),
    }


def _r_table(path, dtype):
    with path.open() as stream:
        try:
            return [[dtype(cell) for cell in row] for row in csv.reader(stream, delimiter="\t")]
        except ValueError as error:
            raise ValueError(f"{path.name}: {error}") from error


def _check_r(reference, observed):
    for name in TABLES:
        file = name + ".tsv"
        dtype = str if name in {"alphabet", "mvad-group", "mvad"} else float
        if name == "r-fitted":
            dtype = int
        want = _r_table(reference / file, dtype)
        got = _r_table(observed / file, dtype)
        compare(want, got, file, rel_tol=1e-14)
    # Preserve all R diagnostics, labels and printed tables. Only elapsed time varies.
    pattern = r"(?m)^( \[>\] elapsed time: )[0-9.eE+-]+( secs)$"
    for name in R_LOGS:
        file = name + "-R.log"
        want, got = (
            re.sub(pattern, r"\1<time>\2", (p / file).read_text()).splitlines()
            for p in (reference / "reproduced", observed)
        )
        compare(want, got, file)


def _check_mvad(observed, cases):
    rows = np.loadtxt(observed / "mvad.tsv", dtype=str)
    weights = np.loadtxt(observed / "weights.tsv")
    distance = np.count_nonzero(rows[:, None] != rows, axis=-1)
    compare(distance.tolist(), np.loadtxt(observed / "r-HAM.tsv", dtype=int).tolist(), "R HAM")
    discrepancy = (
        sum(weights[i] * weights[j] * distance[i, j] for i in range(len(weights)) for j in range(i))
        / sum(weights) ** 2
    )
    compare([float(discrepancy)] * 2, cases["mvad/discrepancy"]["return"], "mvad/discrepancy")
    groups = np.loadtxt(observed / "mvad-group.tsv", dtype=str)
    compare([{"no": 2, "yes": 3}[g] for g in groups], cases["mvad/tree"]["return"], "mvad/tree")
    compare(
        np.loadtxt(observed / "r-fitted.tsv", dtype=int).tolist(),
        cases["mvad/tree"]["return"],
        "R fitted",
    )
    log = (observed / "mvad-R.log").read_text()
    metrics = re.findall(r"^\$(R2|Fstat|pvalue|medoids)\s*\n\[1\]\s*([^\n]+)", log, re.M)
    compare(["R2", "Fstat", "pvalue", "medoids"] * 2, [name for name, _ in metrics], "R quality")
    for j, (name, w) in enumerate([("weighted", weights), ("unit", np.ones_like(weights))]):
        key = f"quality/{name}"
        expected = expected_quality(distance, w)
        compare(expected, cases[key], key, rel_tol=1e-12)
        r = metrics[4 * j : 4 * j + 4]
        compare(
            [float(val) for _, val in r[:3]], cases[key]["expected_R"], f"R {key}", rel_tol=1e-12
        )
        compare(
            [int(i) - 1 for i in r[3][1].split()], cases[key]["python_medoids"], f"R {key} medoids"
        )


def _emlt_principal_values(record, fields, actual):
    """Near-zero eigenvalues are compared before their ill-conditioned square root."""
    expected = fields["sdev"]
    values = actual.get("sdev") if isinstance(actual, dict) else None
    if type(values) is not list or len(expected) != len(values):
        _mismatch(record + ".sdev", len(expected), values)
    if not all(type(v) is float and math.isfinite(v) and v >= 0 for v in values):
        _mismatch(record + ".sdev (finite, non-negative)", expected, values)
    # Compare signed, typed active count and every returned field, including any additions.
    compare(fields | {"sdev": expected[:-1]}, actual | {"sdev": values[:-1]}, record)
    roundoff = np.finfo(float).eps * len(expected) * expected[0] ** 2
    compare(expected[-1] ** 2, values[-1] ** 2, record + ".last_variance", abs_tol=roundoff)


def _candidate_contract(cases, extras, formats):
    # TX-001: each attempted edit of storage is refused before it can affect any consumer.
    base = cases["mutation/replace"]["before"]
    readonly = {"before": base, "after": base, "exception": "assignment destination is read-only"}
    for op in ("write", "view", "allzero"):
        cases["mutation/" + op] = readonly
    cases["mutation/aug"] = readonly | {"exception": "output array is read-only"}
    for op in ("aug", "write", "view", "allzero"):
        values = ("-1", "0", "nan", "inf") if op in ("write", "view") else ("-1",)
        for value in values:
            for name in (
                "trate",
                "count",
                "time",
                "unweighted",
                "statd",
                "cost",
                "cost-time",
                "om",
                "ham",
                "tab",
                "plot",
                "rf",
                "tree",
            ):
                cases[f"weight/{op}/{value}/{name}"] = cases[f"weight/fresh/-1/{name}"]
    # TX-009: the labelled tensor and its explicitly time-moved control denote the same cost.
    for width in (2, 3):
        for route in ("square", "ref", "sets"):
            cases[f"axis/{width}/named/{route}"] = cases[f"axis/{width}/moved/{route}"]
    # TX-013, TX-014: one shape diagnostic and the dropped-person active spectrum.
    for name in ("scalar", "one-dimensional", "three-dimensional"):
        formats["predict-" + name] = formats["predict-wrong-width"]
    # The archived writer calls all *observed* situations "active", including C1.
    extras["EMLT-zero-only"] = extras["EMLT-drop"] | {"active": 9}


def independent_emlt():
    """Build the active profile geometry by direct counting on positive-weight individuals."""
    rows = ["ABBA", "AABA", "BAAB", "BABA", "AABB", "BBAA"]
    weights = [1, 2, 3, 1, 1, 2]
    support = [(t, c) for t in range(4) for c in "ABC" if any(row[t] == c for row in rows)]
    profiles = []
    for t, c in support:
        mass = sum(w for row, w in zip(rows, weights) if row[t] == c)
        p = np.array(
            [
                (
                    sum(w for row, w in zip(rows, weights) if row[t] == c and row[u] == d)
                    / (mass * (1 + u - t))
                    if u >= t
                    else 0.0
                )
                for u, d in support
            ]
        )
        profiles.append(p / sum(p))
    profiles = np.array(profiles)
    diff = profiles[:, None, :] - profiles[None, :, :]
    distances = np.sum(diff**2 / profiles.sum(axis=0), axis=2)
    center = np.eye(len(support)) - 1 / len(support)
    gram = -0.5 * center @ distances @ center
    return {
        "active": [3 * t + "ABC".index(c) for t, c in support],
        "distances": distances.tolist(),
        "benz_covariance": gram.tolist(),
        "sdev": (
            np.linalg.svd((gram - gram.mean(axis=0)) / gram.std(axis=0), compute_uv=False)
            / math.sqrt(len(support))
        ).tolist(),
    }


def check_cases(cases, observed_cases):
    # A maximum absolute error has a scale-specific budget and cannot be negative.
    tolerances = {
        "mvad/DHD/square": 1e-12,
        "mvad/DHD/ref": 1e-12,
        "mvad/OM/square": 1e-12,
        "mvad/OM/ref": 1e-12,
        "mvad/cost": 1e-14,
        "mvad/trate": 1e-15,
        "mvad/freq": 1e-15,
    }
    _keys(cases, observed_cases, "case IDs")
    for key, fields in cases.items():
        if key in tolerances:
            value = observed_cases[key].get("return", {}).get("maxabs")
            if type(value) is not float or not 0.0 <= value <= tolerances[key]:
                _mismatch(key + ".maxabs", f"[0, {tolerances[key]}]", value)
            # All other fields and exact dimensions still have to match.
            fields = {"return": fields["return"] | {"maxabs": value}}
        compare(fields, observed_cases[key], key)


def check_extras(extras, observed_extras):
    _keys(extras, observed_extras, "supplementary IDs")
    for key, value in extras.items():
        if (
            key
            in (
                "EMLT-drop",
                "EMLT-positive",
                "EMLT-unweighted",
                "EMLT-zero-other-existing",
                "EMLT-zero-only",
            )
            and "sdev" in value
        ):
            _emlt_principal_values(key, value, observed_extras[key])
        else:
            compare(value, observed_extras[key], key)


def check_successor_controls(observed, *, corrected=False):
    expected = {}
    with localcontext() as ctx:
        ctx.prec = 90
        for base, delta in ((10**16, 170000000), (10**18, 3000000000)):
            a, b = (Decimal.from_float(float(n)) for n in (base, base + delta))
            mean = (a + b) / 2
            g2 = float(4 * (a * (a / mean).ln() + b * (b / mean).ln()))
            expected[str(base)] = [g2, math.erfc(math.sqrt(g2 / 2))]
    # Total medoid cost 2c+1, two within-group costs of one, df (1,2).
    f = 2e20
    expected["rf"] = [f, 2 / (f + 2) / (1 + math.sqrt(f / (f + 2)))]
    # TraMineR 2.2-14 and stats::loglin on [[1e6, 1], [0, 1e6]], after 20 sweeps.
    expected["structural_fit"] = {
        "LRT": 49364.020049546489,
        "warnings": ["algorithm did not converge"],
    }
    expected["caption_F"] = 2e40
    expected["residual_lines"] = [2.5e-21, 2.5e-21, 0.25]
    for name in ("seqMD", "seqdistmc"):
        na = float("nan")
        expected[name] = {
            "distinct": 3,
            "same_padding": True,
            "costs": [[0.0, 2.0, na], [2.0, 0.0, na], [na, na, 0.0]],
            "refusal": "NA indel and/or substitution CAT costs, cannot compute MD distances!",
        }
    if corrected:
        expected["structural_fit"] = {
            "df": 0.0,
            "LRT": 0.0,
            "v": 0.0,
            "p(LRT)": math.nan,
            "p(v)": math.nan,
            "warnings": [],
        }
        exact_null = {"df": 1.0, "LRT": 0.0, "v": 0.0, "p(LRT)": 1.0, "p(v)": 1.0}
        expected["dense_null"] = [exact_null] * 6
        expected["sparse_null"] = [exact_null] * 4
        # F = c² with one degree of freedom in both numerator and denominator.
        expected["overflowing_rf"] = [1.0, math.inf, 2 / math.pi * math.atan(1 / 1e160)]
        # The exact fit is the product of row and column factors [1, 2, 4],
        # with the lower right cell omitted. Transfers of ±2**110 preserve margins.
        with localcontext() as ctx:
            ctx.prec = 120
            scale, transfer = Decimal(2) ** 160, Decimal(2) ** 110
            cells = [scale, 2 * scale, 2 * scale, 4 * scale]
            seen = [
                cells[0] + transfer,
                cells[1] - transfer,
                cells[2] - transfer,
                cells[3] + transfer,
            ]
            g = float(2 * sum(o * (o / e).ln() for o, e in zip(seen, cells)))
            pstat = sum((o - e) ** 2 / e for o, e in zip(seen, cells))
            effect = float((pstat / (2 * 33 * scale)).sqrt())
        expected["sparse_near_null"] = [
            {"df": 3.0, "LRT": g, "v": effect, "p(LRT)": 0.0, "p(v)": 0.0}
        ] * 4
        expected["scaled_rf"] = [[161 / 163, 161.0, 2 / 163 / (1 + math.sqrt(161 / 163))]] * 3
        names = ["A", "B_with_C", "A_with_B", "C"]
        states = ["0011", "0101", "0011", "0011"]
        pair_names = [
            "A_with_B_with_C",
            "A_with_A_with_B",
            "A_with_C",
            "B_with_C_with_A_with_B",
            "B_with_C_with_C",
            "A_with_B_with_C [1]",
        ]
        expected["pair_tables"] = []
        for label, (i, j) in zip(pair_names, itertools.combinations(range(4), 2)):
            diagonal = states[i] == states[j]
            g = 8 * math.log(2) if diagonal else 0.0
            expected["pair_tables"].append(
                {
                    "label": label,
                    "axes": [names[i], names[j]],
                    "levels": [["0", "1"], ["0", "1"]],
                    "counts": [[2.0, 0.0], [0.0, 2.0]] if diagonal else [[1.0, 1.0], [1.0, 1.0]],
                    "stats": {
                        "df": 1.0,
                        "LRT": g,
                        "p(LRT)": math.erfc(math.sqrt(g / 2)),
                        "v": 1.0 if diagonal else 0.0,
                        "p(v)": math.erfc(math.sqrt(2)) if diagonal else 1.0,
                    },
                }
            )
    compare(expected, read_json(observed / "successor-controls.json"), "successor", abs_tol=0)


def validate(reference: Path, observed: Path, profile: str):
    authenticate(
        reference,
        [*OUTPUTS, *(s + ".tsv" for s in TABLES), *("reproduced/" + s + "-R.log" for s in R_LOGS)],
    )
    cases, extras, formats, masses = (read_json(reference / file) for file in OUTPUTS)
    observed_cases, observed_extras, observed_formats, observed_masses = (
        read_json(observed / file) for file in OUTPUTS
    )
    if profile in {"successor-v3", "second-verification-v4"}:
        check_successor_controls(observed, corrected=profile == "second-verification-v4")
    if profile in {"candidate-v2", "successor-v3", "second-verification-v4"}:
        _candidate_contract(cases, extras, formats)
        support = independent_emlt()
        # In two ten-person groups (0..9 and 10000..10009), the total distance
        # to a global median is 100000 and the within-group medians cost 25 each.
        high_f = 18.0 * (100000 / 50 - 1)
        compare(
            {"Fstat": high_f, "pvalue": float(betainc(9, 0.5, 18 / (18 + high_f)))},
            read_json(observed / "rf-tail.json"),
            "high-separation RF",
            abs_tol=0,
            rel_tol=2e-12,
        )
        active = read_json(observed / "emlt-support.json")
        _emlt_principal_values("active EMLT", support, active)
    elif profile != "baseline-v1":
        raise ValueError(f"unknown audit profile {profile}")
    check_cases(cases, observed_cases)
    check_extras(extras, observed_extras)
    compare(formats, observed_formats, "format-stochastic")
    compare(masses, observed_masses, "mass-sweep")
    _check_r(reference, observed)
    _check_mvad(observed, observed_cases)
    return len(cases)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("observed", type=Path)
    parser.add_argument(
        "--profile",
        choices=("baseline-v1", "candidate-v2", "successor-v3", "second-verification-v4"),
        required=True,
    )
    args = parser.parse_args()
    total = validate(args.reference, args.observed, args.profile)
    print(
        f"{args.profile}: verified {total} case records, three supplements, 12 tables and four R logs"
    )


if __name__ == "__main__":
    main()
