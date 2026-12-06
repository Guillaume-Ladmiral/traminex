"""Collect and validate fresh candidate results with the sealed November 2026 probes.

Run from the candidate checkout with its development Python:
    python scripts/replay_audit_candidate.py AUDIT_DIRECTORY NEW_DIRECTORY --r-lib R_LIBRARY
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np

if __package__:
    from .check_audit_replay import authenticate, validate
else:  # Run as a script from the checkout.
    from check_audit_replay import authenticate, validate


def capture_candidate_controls(destination):
    import traminex as tx

    rows = [list(row) for row in ("ABBA", "AABA", "BAAB", "BABA", "AABB", "BBAA", "CABA")]
    fit = tx.seqemlt(tx.seqdef(rows, alphabet=list("ABC"), weights=[1, 2, 3, 1, 1, 2, 0]))
    active = np.flatnonzero(np.isfinite(np.diag(fit.distance_matrix)))
    record = {
        "active": active.tolist(),
        "distances": fit.distance_matrix[np.ix_(active, active)].tolist(),
        "benz_covariance": fit.benz_covariance.tolist(),
        "sdev": fit.sdev.tolist(),
    }
    (destination / "emlt-support.json").write_text(json.dumps(record, indent=2) + "\n")
    people = np.r_[np.arange(10), 10000 + np.arange(10)]
    rf = tx.dissrf(np.abs(people[:, None] - people), k=2, sortv=np.arange(20))
    (destination / "rf-tail.json").write_text(
        json.dumps({name: rf[name] for name in ("Fstat", "pvalue")}) + "\n"
    )
    observations = {}
    for base, delta in ((10**16, 170000000), (10**18, 3000000000)):
        weights = [base, base + delta, base + delta, base]
        left = tx.seqdef([["A"], ["A"], ["B"], ["B"]], weights=weights)
        right = tx.seqdef([["X"], ["Y"], ["X"], ["Y"]], weights=weights)
        row = tx.seqdomassoc([left, right], struct_zero=False).iloc[0]
        observations[str(base)] = [float(row["LRT"]), float(row["p(LRT)"])]
    sparse_domains = [
        tx.seqdef([[state] for state in states], weights=[1e6, 1, 1e6]) for states in ("AAB", "XYY")
    ]
    with warnings.catch_warnings(record=True) as diagnostics:
        warnings.simplefilter("always")
        row = tx.seqdomassoc(sparse_domains, struct_zero=True).iloc[0]
    observations["structural_fit"] = {
        **{name: float(value) for name, value in row.items()},
        "warnings": [str(item.message) for item in diagnostics],
    }
    matrix = np.full((4, 4), 1e20)
    np.fill_diagonal(matrix, 0)
    matrix[0, 1] = matrix[1, 0] = matrix[2, 3] = matrix[3, 2] = 1
    fit = tx.dissrf(matrix, k=2, sortv=np.arange(4))
    observations["rf"] = [fit["Fstat"], fit["pvalue"]]
    from matplotlib import pyplot as plt

    states = tx.seqdef([["A"], ["B"], ["C"], ["D"]])
    fig, _ = tx.seqplot_rf(states, matrix, k=2, sortv=np.arange(4))
    observations["caption_F"] = float(fig._suptitle.get_text().split("F=")[1])
    plt.close(fig)
    fig, ax = tx.seqdiffplot(
        states,
        [1, 1, 2, 2],
        stat="Residuals",
        cmprange=[0, 0],
        seqdist_args={"method": "HAM", "sm": matrix, "norm": "none"},
    )
    observations["residual_lines"] = [float(line.get_ydata()[0]) for line in ax.lines]
    plt.close(fig)
    short = tx.STSList(np.array([[0], [1]]), alphabet=["%", "A"])
    long = tx.seqdef([["X", "X"], ["X", "X"]])
    for function in (tx.seqMD, tx.seqdistmc):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            options = dict(method="HAM", sm="CONSTANT")
            joint = function([short, long], what="MDseq", **options)
            sm = function([short, long], what="cost", **options)["sm"]
            i, pad = joint.data[0]
            j, other_pad = joint.data[1]
            try:
                function([short, long], what="diss", **options)
            except ValueError as error:
                refusal = str(error)
            else:
                refusal = None
            observations[function.__name__] = {
                "distinct": len({i, j, pad}),
                "same_padding": bool(pad == other_pad),
                "costs": sm[np.ix_([i, j, pad], [i, j, pad])].tolist(),
                "refusal": refusal,
            }

    def weighted_domains(counts):
        cells = np.argwhere(counts > 0)
        return [
            tx.seqdef([[str(i)] for i in column], weights=counts[tuple(cells.T)])
            for column in cells.T
        ]

    observations["dense_null"] = []
    for exponent in (0, 128, 160):
        domains = weighted_domains(np.ldexp([[6.0, 7.0], [12.0, 14.0]], exponent))
        for pair in (domains, domains[::-1]):
            observations["dense_null"].append(
                tx.seqdomassoc(pair, struct_zero=False).iloc[0].to_dict()
            )
    observations["sparse_null"] = []
    for size in (10, 200):
        domains = weighted_domains(np.array([[size, 1, 1], [0, size, size]]))
        for pair in (domains, domains[::-1]):
            observations["sparse_null"].append(tx.seqdomassoc(pair).iloc[0].to_dict())
    sparse = np.ldexp(np.array([[1.0, 2.0, 4.0], [2.0, 4.0, 8.0], [4.0, 8.0, 0.0]]), 160)
    sparse[:2, :2] += 2.0**110 * np.array([[1, -1], [-1, 1]])
    observations["sparse_near_null"] = [
        tx.seqdomassoc(weighted_domains(table)).iloc[0].to_dict()
        for table in (sparse, sparse.T, sparse[::-1], sparse[:, ::-1])
    ]
    huge = np.array([[0.0, 1.0, 1e160], [1.0, 0.0, 1e160], [1e160, 1e160, 0.0]])
    quality = tx.dissrf(huge, k=2, sortv=np.arange(3), squared=True, grp_meth="first")
    observations["overflowing_rf"] = [quality[key] for key in ("R2", "Fstat", "pvalue")]
    observations["scaled_rf"] = []
    for exponent in (-600, 0, 520):
        scaled = np.ldexp(
            np.array(
                [
                    [0.0, 1.0, 9.0, 9.0],
                    [1.0, 0.0, 9.0, 9.0],
                    [9.0, 9.0, 0.0, 1.0],
                    [9.0, 9.0, 1.0, 0.0],
                ]
            ),
            exponent,
        )
        quality = tx.dissrf(scaled, k=2, sortv=np.arange(4), squared=True)
        observations["scaled_rf"].append([quality[key] for key in ("R2", "Fstat", "pvalue")])
    named = tx.seqdomassoc(
        [tx.seqdef([[state] for state in domain]) for domain in ("0011", "0101", "0011", "0011")],
        dnames=["A", "B_with_C", "A_with_B", "C"],
        struct_zero=False,
        cross_table=True,
    )
    observations["pair_tables"] = []
    for label, row in named.iterrows():
        table = named.attrs["cross_tables"][label]
        observations["pair_tables"].append(
            {
                "label": label,
                "axes": [table.index.name, table.columns.name],
                "levels": [table.index.tolist(), table.columns.tolist()],
                "counts": table.to_numpy().tolist(),
                "stats": row.to_dict(),
            }
        )
    (destination / "successor-controls.json").write_text(json.dumps(observations, indent=2) + "\n")
    distance = np.abs(np.arange(4)[:, None] - np.arange(4))
    failures = []
    for weights in itertools.product(range(4), repeat=4):
        if not sum(weights):
            continue
        w = 4 * np.array(weights) / sum(weights)
        end = w.cumsum()
        for k in (2, 3, 4):
            expected = np.array(
                [
                    np.maximum(0, np.minimum(end, (i + 1) * 4 / k) - np.maximum(end - w, i * 4 / k))
                    for i in range(k)
                ]
            )
            rf = tx.dissrf(distance, k=k, sortv=np.arange(4), weights=weights)
            actual = np.zeros_like(expected)
            for i, (index, mass) in enumerate(
                zip(rf["index_list"], rf["weights_list"], strict=True)
            ):
                actual[i, index] = mass
            if not np.allclose(actual, expected, atol=1e-14, rtol=0):
                failures.append([weights, k, expected.tolist(), actual.tolist()])
    (destination / "mass-sweep.json").write_text(json.dumps(failures, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--r-lib", type=Path, required=True)
    args = parser.parse_args()
    archive = args.archive.resolve()
    destination = args.destination.resolve()
    destination.mkdir(mode=0o700)
    probes = archive / "probes"
    r_probes = ("oracle-verified", "zero-emlt", "separator-tilde", "void-sep")
    py_probes = (
        "cases-verified",
        "extras-independent",
        "format-stochastic",
        "separator-tilde",
        "void-sep",
    )
    authenticate(
        archive,
        [
            "shim/sitecustomize.py",
            *("probes/" + s + ".R" for s in r_probes),
            *("probes/" + s + ".py" for s in py_probes),
        ],
    )
    repo = Path(__file__).resolve().parents[1]
    env = os.environ | {
        "A": str(destination),
        "PYTHONPATH": os.pathsep.join(map(str, (archive / "shim", repo))),
        "R_LIBS": str(args.r_lib.resolve()),
        "PYTHONNOUSERSITE": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(destination / "mpl"),
        "NUMBA_CACHE_DIR": str(destination / "numba"),
        "OMP_NUM_THREADS": "2",
        "NUMBA_NUM_THREADS": "2",
        "OPENBLAS_NUM_THREADS": "1",
    }

    def run(cmd, name):
        with (destination / (name + ".log")).open("w") as log:
            subprocess.run(cmd, cwd=repo, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)

    run(
        [
            sys.executable,
            "-c",
            "import traminex; from pathlib import Path; print(traminex.__file__); "
            "assert Path(traminex.__file__).resolve().parent == Path.cwd()/'traminex'",
        ],
        "import-origin",
    )
    for name in r_probes:
        run(
            ["Rscript", "--vanilla", probes / (name + ".R")],
            ("mvad" if name == "oracle-verified" else name) + "-R",
        )
    for name in py_probes:
        run([sys.executable, probes / (name + ".py")], name)
    run(
        [
            sys.executable,
            "-c",
            "from scripts.replay_audit_candidate import capture_candidate_controls; "
            "from pathlib import Path; import sys; capture_candidate_controls(Path(sys.argv[1]))",
            destination,
        ],
        "active-support-and-masses",
    )
    total = validate(archive, destination, "second-verification-v4")
    print(
        f"Verified {total} candidate cases and supplementary, R and active-support results in {destination}"
    )


if __name__ == "__main__":
    main()
