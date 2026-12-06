"""Public numerical and state-identity controls for the November 27 review."""

import warnings
from collections import Counter
from decimal import Decimal, localcontext
from itertools import combinations
from math import erfc, log, sqrt

import numpy as np
import pytest

import traminex as tx


@pytest.mark.parametrize("struct_zero", [False, True])
@pytest.mark.parametrize(
    "counts",
    [
        [3, 4, 4, 3],
        [1, 2, 3, 6],
        [11, 9, 8, 12],
        [1e16, 1e16 + 170000000, 1e16 + 170000000, 1e16],
        [1e18, 1e18 + 3000000000, 1e18 + 3000000000, 1e18],
        [3e-200, 4e-200, 4e-200, 3e-200],
    ],
)
def test_domain_association_from_represented_counts(counts, struct_zero):
    x = tx.seqdef([["A"], ["A"], ["B"], ["B"]], weights=counts)
    y = tx.seqdef([["X"], ["Y"], ["X"], ["Y"]], weights=counts)
    with localcontext() as ctx:
        ctx.prec = 90
        cells = [Decimal.from_float(float(value)) for value in counts]
        total = sum(cells)
        expected = [
            sum(cells[2 * i : 2 * i + 2]) * sum(cells[j::2]) / total
            for i in range(2)
            for j in range(2)
        ]
        g = float(2 * sum(o * (o / e).ln() for o, e in zip(cells, expected)))
        v = float((sum((o - e) ** 2 / e for o, e in zip(cells, expected)) / total).sqrt())
    for domains in ([x, y], [y, x]):
        result = tx.seqdomassoc(domains, struct_zero=struct_zero, cross_table=True)
        row = result.iloc[0]
        assert list(result) == ["df", "LRT", "p(LRT)", "v", "p(v)"]
        assert row["df"] == 1
        np.testing.assert_allclose(row["LRT"], g, rtol=1e-10, atol=0)
        np.testing.assert_allclose(row["p(LRT)"], erfc(sqrt(g / 2)), rtol=1e-10, atol=0)
        np.testing.assert_allclose(row["v"], v, rtol=1e-10, atol=0)
        table = result.attrs["cross_tables"]["Dom1_with_Dom2"]
        raw = np.reshape(counts, (2, 2))
        np.testing.assert_array_equal(table, raw if domains[0] is x else raw.T)
    unit = tx.seqdomassoc([x, y], weighted=False, struct_zero=struct_zero).iloc[0]
    assert unit["LRT"] == unit["v"] == 0
    assert unit["p(LRT)"] == unit["p(v)"] == 1


@pytest.mark.filterwarnings("ignore:.*max substitution cost less or equal to 0")
@pytest.mark.parametrize("wrapper", [tx.seqMD, tx.seqdistmc])
@pytest.mark.parametrize("sep", ["+", "::"])
@pytest.mark.parametrize("void", ["%", "@"])
def test_cat_literal_state_and_padding(wrapper, sep, void):
    # Include marker-shaped user labels, also in the reverse case order.
    alphabet = ["%", "A", "<VOID>", "<VOID:1>", "*"]
    previous = None
    for order in (np.arange(len(alphabet)), np.arange(len(alphabet))[::-1]):
        short = tx.STSList(order[:, None], alphabet=alphabet, void=void)
        long = tx.seqdef([["X", "X"]] * len(order))
        assert short.void_code is None and short.nr_code is None
        np.testing.assert_array_equal(short.data[:, 0], order)
        opts = dict(method="HAM", ch_sep=sep, sm="CONSTANT", indel=[1 + np.arange(5) / 10, 1])
        with pytest.warns(UserWarning, match="different length"):
            combined = wrapper([short, long], what="MDseq", **opts)
        with pytest.warns(UserWarning, match="different length"):
            costs = wrapper([short, long], what="cost", **opts)
        codes = combined.data[:, 0]
        pad = combined.data[0, 1]
        assert pad not in codes and len(set(codes)) == len(order)
        assert np.all(combined.data[:, 1] == pad)
        assert costs["alphabet"] == list(combined.alphabet)
        if previous is not None:
            assert previous == list(combined.alphabet)
        previous = list(combined.alphabet)
        sm = costs["sm"]
        np.testing.assert_array_equal(sm[np.ix_(codes, codes)], 2 * (1 - np.eye(len(order))))
        assert np.isnan(sm[pad, codes]).all() and np.isnan(sm[codes, pad]).all()
        assert sm[pad, pad] == 0
        np.testing.assert_array_equal(costs["indel"][codes], 2 + order / 10)
        assert np.isnan(costs["indel"][pad])
        with (
            pytest.warns(UserWarning, match="different length"),
            pytest.raises(ValueError, match="NA indel and/or substitution CAT costs"),
        ):
            wrapper([short, long], what="diss", **opts)


@pytest.mark.parametrize("method", ["prop", "first", "random"])
@pytest.mark.parametrize("c", [np.nextafter(0.5, 1.0), 9.0, 1e9, 1e16, 1e20])
@pytest.mark.parametrize("squared", [False, True])
def test_rf_quality_from_medoid_costs(c, method, squared):
    if squared and c < 1:
        c = sqrt(c)
    matrix = np.full((4, 4), c)
    np.fill_diagonal(matrix, 0)
    matrix[0, 1] = matrix[1, 0] = matrix[2, 3] = matrix[3, 2] = 1
    fit = tx.dissrf(matrix, k=2, sortv=[1, 2, 3, 4], grp_meth=method, squared=squared)
    np.testing.assert_array_equal(fit["medoids"], [0, 2])
    with localcontext() as ctx:
        ctx.prec = 90
        # The cost matrix uses binary64 powered distances. Round each cost
        # once, then sum those represented inputs independently at 90 digits.
        powered = float(Decimal.from_float(float(c)) ** (2 if squared else 1))
        total = 1 + 2 * Decimal.from_float(powered)
        expected = float(total - 2)
        r2 = float((total - 2) / total)
    np.testing.assert_allclose(fit["R2"], r2, rtol=2e-14, atol=0)
    np.testing.assert_allclose(fit["Fstat"], expected, rtol=2e-14, atol=0)
    # Rationalized upper tail of F(1,2), stable even when the CDF rounds to one.
    p = 1 if expected < 0 else 2 / (expected + 2) / (1 + sqrt(expected / (expected + 2)))
    np.testing.assert_allclose(fit["pvalue"], p, rtol=2e-14, atol=0)


@pytest.mark.parametrize("wrapper", [tx.seqMD, tx.seqdistmc])
def test_cat_generated_label_is_reserved_before_allocation(wrapper):
    short = tx.STSList(np.array([[0], [1], [0]]), alphabet=["%", "A"])
    long = tx.seqdef([["X", "X"], ["X", "X"], ["X<CAT:1>", "X"]])
    with pytest.warns(UserWarning, match="different length"):
        joint = wrapper([short, long], what="MDseq", ch_sep="+")
    real, pad = joint.data[0]
    real_suffix = joint.data[2, 0]
    assert len({real, pad, real_suffix}) == 3
    assert joint.alphabet[real] == "%+X"
    assert joint.alphabet[real_suffix] == "%+X<CAT:1>"
    assert joint.data[1, 1] == joint.data[2, 1] == pad


@pytest.mark.parametrize("display", ["representatives", "discrepancy"])
def test_rendered_quality_retains_finite_within_group_cost(display, capsys):
    from matplotlib import pyplot as plt

    x = tx.seqdef([["A"], ["B"], ["C"], ["D"]])
    cross = 1e20
    matrix = np.full((4, 4), cross)
    matrix[:2, :2] = matrix[2:, 2:] = 1
    np.fill_diagonal(matrix, 0)
    if display == "representatives":
        fig, _ = tx.seqplot_rf(x, matrix, k=2, sortv=[1, 2, 3, 4])
        try:
            # Two within-group costs of 1, and global squared cost 1 + 2*c**2.
            expected = 2 * cross**2 - 1
            label = fig._suptitle.get_text().split("F=")[1]
            assert float(label) == pytest.approx(expected, rel=1e-14)
            printed = capsys.readouterr().err.split("F statistic: ")[1]
            assert float(printed) == pytest.approx(expected, rel=1e-6)
        finally:
            plt.close(fig)
    else:
        fig, ax = tx.seqdiffplot(
            x,
            [1, 1, 2, 2],
            stat="Residuals",
            cmprange=[0, 0],
            seqdist_args={"method": "HAM", "sm": matrix, "norm": "none"},
        )
        try:
            # Two within-group inertias of 1/2. The total has four observations.
            ratio = 1 / (cross + 0.5)
            values = [line.get_ydata()[0] for line in ax.lines]
            np.testing.assert_allclose(values, [ratio / 4, ratio / 4, 0.25], atol=0, rtol=1e-14)
        finally:
            plt.close(fig)


def _contingency_domains(counts, *, replicate=False):
    counts = np.asarray(counts)
    coordinates = np.argwhere(counts > 0)
    weights = counts[tuple(coordinates.T)]
    if replicate:
        coordinates = np.repeat(coordinates, weights, axis=0)
        weights = None
    return [
        tx.seqdef(
            [[labels[i]] for i in col],
            alphabet=list(labels[:size]),
            weights=weights,
            cnames=["position"],
        )
        for col, labels, size in zip(coordinates.T, ("ABCDE", "VWXYZ"), counts.shape)
    ]


def test_structural_association_saturated_fit():
    domains = _contingency_domains([[1e6, 1], [0, 1e6]])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        row = tx.seqdomassoc(domains, struct_zero=True).iloc[0]
    assert row["df"] == 0
    assert row["LRT"] == row["v"] == 0
    assert np.isnan(row["p(LRT)"]) and np.isnan(row["p(v)"])


@pytest.mark.parametrize("power", [0, 128, 160])
@pytest.mark.parametrize("reverse", [False, True])
def test_dense_domain_independence_exact(power, reverse):
    counts = np.ldexp(np.array([[6.0, 7.0], [12.0, 14.0]]), power)
    for table in (counts, counts[::-1, :], counts[:, ::-1], counts[::-1, ::-1]):
        domains = _contingency_domains(table)
        if reverse:
            domains.reverse()
        result = tx.seqdomassoc(domains, struct_zero=False, cross_table=True)
        np.testing.assert_array_equal(
            result.attrs["cross_tables"]["Dom1_with_Dom2"], table.T if reverse else table
        )
        row = result.iloc[0]
        assert row["df"] == 1
        assert row["LRT"] == row["v"] == 0
        assert row["p(LRT)"] == row["p(v)"] == 1


@pytest.mark.parametrize("n", [10, 200])
@pytest.mark.parametrize("replicate", [False, True])
def test_structural_association_exact_null(n, replicate):
    domains = _contingency_domains([[n, 1, 1], [0, n, n]], replicate=replicate)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for pair in (domains, domains[::-1]):
            row = tx.seqdomassoc(pair, struct_zero=True).iloc[0]
            assert row["df"] == 1
            assert row["LRT"] == row["v"] == 0
            assert row["p(LRT)"] == row["p(v)"] == 1


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("empty", [False, True])
def test_structural_association_disconnected_alternative(reverse, empty):
    # A 2x2 cycle, a disconnected singleton and an optional empty column.
    # The four fitted cycle cells are 4, and the singleton remains 100.
    table = [[6, 2, 0], [2, 6, 0], [0, 0, 100]]
    if empty:
        table = [row + [0] for row in table]
    domains = _contingency_domains(table)
    if reverse:
        domains.reverse()
    row = tx.seqdomassoc(domains, struct_zero=True).iloc[0]
    g = 4 * (6 * log(6 / 4) + 2 * log(2 / 4))
    assert row["df"] == 1
    assert row["LRT"] == pytest.approx(g, rel=1e-14)
    assert row["v"] == pytest.approx(sqrt(4 / (116 * 2)), rel=1e-14)
    assert row["p(LRT)"] == pytest.approx(erfc(sqrt(g / 2)), rel=1e-14)
    assert row["p(v)"] == pytest.approx(erfc(sqrt(2)), rel=1e-14)


def test_dense_association_retains_weight_invisible_in_rounded_cell():
    scale = 2.0**128
    weights = [6 * scale, 7 * scale, 12 * scale, 14 * scale, 1e20]
    domains = [
        tx.seqdef([[state] for state in column], weights=weights) for column in ("AABBA", "XYXYX")
    ]
    with localcontext() as ctx:
        ctx.prec = 100
        a, b, c, d, extra = map(Decimal.from_float, weights)
        a += extra
        total = a + b + c + d
        cells = (a, b, c, d)
        expected = [
            (a + b) * (a + c) / total,
            (a + b) * (b + d) / total,
            (c + d) * (a + c) / total,
            (c + d) * (b + d) / total,
        ]
        g = float(2 * sum(o * (o / e).ln() for o, e in zip(cells, expected)))
        pearson = sum((o - e) ** 2 / e for o, e in zip(cells, expected))
        v = float((pearson / total).sqrt())
    assert g > 0
    for pair in (domains, domains[::-1]):
        row = tx.seqdomassoc(pair, struct_zero=False).iloc[0]
        assert row["LRT"] == pytest.approx(g, rel=1e-14, abs=0)
        assert row["v"] == pytest.approx(v, rel=1e-14, abs=0)
        assert row["p(LRT)"] == pytest.approx(erfc(sqrt(g / 2)), rel=1e-14, abs=0)


@pytest.mark.parametrize("transpose", [False, True])
def test_structural_association_with_coupled_cycles(transpose):
    expected = np.array([[200, 2, 1], [800, 8, 4], [20_000_000, 200_000, 0]])
    observed = expected.copy()
    observed[:2, :2] += [[1, -1], [-1, 1]]
    # The exact factors reproduce every allowed cell and the perturbation
    # preserves both margins, so strict convexity identifies this fit.
    allowed = expected > 0
    want = expected[allowed]
    actual = observed[allowed]
    g = float(2 * sum(o * log(o / e) for o, e in zip(actual, want)))
    pearson = sum((actual - want) ** 2 / want)
    row = tx.seqdomassoc(_contingency_domains(observed.T if transpose else observed)).iloc[0]
    assert row["df"] == 3
    assert row["LRT"] == pytest.approx(g, rel=1e-13)
    assert row["v"] == pytest.approx(sqrt(pearson / (2 * actual.sum())), rel=1e-13)


def test_unreliable_structural_fit_withholds_inference():
    # Eight admissible cells, six active margins and one connected component.
    # The observed table is feasible but a bounded fit can fail on these ratios.
    domains = _contingency_domains([[1e200, 0, 1e-200], [1e200, 1e200, 1e300], [1, 1e300, 1]])
    with warnings.catch_warnings(record=True) as logged:
        warnings.simplefilter("always")
        row = tx.seqdomassoc(domains).iloc[0]
    assert [str(item.message) for item in logged] == ["algorithm did not converge"]
    assert row["df"] == 3
    assert row.drop("df").isna().all()


def _two_pair_distances(scale):
    return np.array([[0, 1, 9, 9], [1, 0, 9, 9], [9, 9, 0, 1], [9, 9, 1, 0]]) * scale


@pytest.mark.parametrize("power", [-600, 0, 520])
@pytest.mark.parametrize("squared", [False, True])
def test_rf_quality_is_scale_invariant(power, squared):
    scale = 2.0**power
    matrix = _two_pair_distances(scale)
    fit = tx.dissrf(matrix, k=2, sortv=[1, 2, 3, 4], weights=np.ones(4), squared=squared)
    np.testing.assert_array_equal(fit["medoids"], [0, 2])
    np.testing.assert_array_equal(fit["dist_list"][1], [0, scale])
    f, r2 = (161, 161 / 163) if squared else (17, 17 / 19)
    np.testing.assert_allclose([fit["R2"], fit["Fstat"]], [r2, f], rtol=2e-14, atol=0)
    expected_p = 2 / (f + 2) / (1 + sqrt(f / (f + 2)))
    assert fit["pvalue"] == pytest.approx(expected_p, rel=2e-14, abs=0)


@pytest.mark.parametrize("power", [-600, 0, 520])
def test_seqrf_and_rendered_quality_are_scale_invariant(power):
    from matplotlib import pyplot as plt

    x = tx.seqdef([["A"], ["B"], ["C"], ["D"]])
    matrix = _two_pair_distances(2.0**power)
    fit = tx.seqrf(x, matrix, k=2, sortv=[1, 2, 3, 4], grp_meth="first", squared=True)
    assert fit["rf"]["Fstat"] == pytest.approx(161)
    fig, _ = tx.seqplot_rf(x, matrix, k=2, sortv=[1, 2, 3, 4])
    try:
        fig.canvas.draw()
        assert float(fig._suptitle.get_text().split("F=")[1]) == pytest.approx(161)
    finally:
        plt.close(fig)


@pytest.mark.parametrize("cross_table", [False, True])
@pytest.mark.parametrize("order", [list(range(8)), [0, 2, 1, 6, 7, 3, 5, 4]])
def test_association_names_keep_each_pair_and_its_statistics(cross_table, order):
    names = ["A", "B_with_C", "A_with_B", "C", "C [1]", "A x B_with_C", "A_with_D", "D_with_C"]
    states = ["0011", "0101", "0011", "0011", "0101", "0101", "0011", "0101"]
    names = [names[i] for i in order]
    states = [states[i] for i in order]
    domains = [tx.seqdef([[s] for s in values]) for values in states]
    result = tx.seqdomassoc(domains, dnames=names, struct_zero=False, cross_table=cross_table)
    pairs = [
        (i, j)
        for i, j in combinations(range(len(names)), 2)
        if set(names[i].split(" x ")).isdisjoint(names[j].split(" x "))
    ]
    assert len(result) == len(pairs) and result.index.is_unique
    labels = Counter(f"{names[i]}_with_{names[j]}" for i, j in pairs)
    if cross_table:
        assert list(result.attrs["cross_tables"]) == list(result.index)
    else:
        assert "cross_tables" not in result.attrs
    for (i, j), (label, row) in zip(pairs, result.iterrows()):
        historical_label = f"{names[i]}_with_{names[j]}"
        if labels[historical_label] == 1:
            assert label == historical_label
        direct = Counter(zip(states[i], states[j]))
        expected = [[direct[a, b] for b in "01"] for a in "01"]
        if cross_table:
            table = result.attrs["cross_tables"][label]
            assert (table.index.name, table.columns.name) == (names[i], names[j])
            assert list(table.index) == list(table.columns) == list("01")
            np.testing.assert_array_equal(table, expected)
        independent = expected == [[1, 1], [1, 1]]
        g, pearson = (0, 0) if independent else (8 * log(2), 4)
        assert row["df"] == 1
        assert row["LRT"] == pytest.approx(g, rel=1e-14)
        assert row["v"] == sqrt(pearson / 4)
        assert row["p(LRT)"] == pytest.approx(erfc(sqrt(g / 2)), rel=1e-14)
        assert row["p(v)"] == pytest.approx(erfc(sqrt(pearson / 2)), rel=1e-14)


def test_association_pair_exclusions_and_invalid_names():
    x = tx.seqdef([["A"], ["B"]])
    empty = tx.seqdomassoc([x, x], dnames=["A x B", "B"], cross_table=True)
    assert empty.empty and empty.attrs["cross_tables"] == {}
    duplicate = tx.seqdomassoc([x, x], dnames=["A", "A"], cross_table=True)
    assert duplicate.empty and duplicate.attrs["cross_tables"] == {}
    with pytest.raises(ValueError, match="one name per domain"):
        tx.seqdomassoc([x, x], dnames=["A"])
    with pytest.raises(AttributeError, match="split"):
        tx.seqdomassoc([x, x], dnames=["A", 1])


@pytest.mark.parametrize("grouping", ["prop", "first", "random"])
@pytest.mark.parametrize("weighted", [False, True])
def test_mds_rf_grouping_and_medoid_survive_distance_scale(grouping, weighted):
    cases = np.array([0.0, 1.0, 3.0, 20.0, 25.0])
    matrix = np.abs(cases[:, None] - cases[None, :])
    weights = np.array([1, 3, 2, 3, 1]) if weighted and grouping == "prop" else None
    options = dict(k=2, grp_meth=grouping, squared=True, random_state=194, weights=weights)
    reference = tx.dissrf(matrix, **options)
    for power in (-600, 520):
        fit = tx.dissrf(np.ldexp(matrix, power), **options)
        np.testing.assert_array_equal(fit["medoids"], reference["medoids"])
        for ours, expected in zip(fit["index_list"], reference["index_list"]):
            np.testing.assert_array_equal(ours, expected)
        for ours, expected in zip(fit["dist_list"], reference["dist_list"]):
            np.testing.assert_array_equal(ours, np.ldexp(expected, power))
        for name in ("R2", "Fstat", "pvalue"):
            assert fit[name] == pytest.approx(reference[name], rel=1e-14, abs=0)


def test_sparse_near_null_retains_exactly_represented_transfers():
    scale = 2.0**160
    expected = np.array([[1.0, 2.0, 4.0], [2.0, 4.0, 8.0], [4.0, 8.0, 0.0]]) * scale
    observed = expected.copy()
    observed[:2, :2] += (scale * 2.0**-50) * np.array([[1, -1], [-1, 1]])
    # The transfers preserve all margins; the allowed cells of the original
    # table are an outer product of row and column factors.
    with localcontext() as ctx:
        ctx.prec = 120
        cells = [
            (Decimal.from_float(float(o)), Decimal.from_float(float(e)))
            for o, e in zip(observed.flat, expected.flat)
            if e
        ]
        g = float(2 * sum(o * (o / e).ln() for o, e in cells))
        pearson = sum((o - e) ** 2 / e for o, e in cells)
        v = float((pearson / (2 * sum(o for o, _ in cells))).sqrt())
    assert g > 0 and v > 0
    for table in (observed, observed.T, observed[::-1], observed[:, ::-1]):
        row = tx.seqdomassoc(_contingency_domains(table)).iloc[0]
        assert row["df"] == 3
        assert row["LRT"] == pytest.approx(g, rel=2e-13, abs=0)
        assert row["v"] == pytest.approx(v, rel=2e-13, abs=0)
        assert row["p(LRT)"] == row["p(v)"] == 0


def test_rf_tail_remains_representable_when_the_f_statistic_overflows():
    c = 1e160
    matrix = np.array([[0.0, 1.0, c], [1.0, 0.0, c], [c, c, 0.0]])
    fit = tx.dissrf(matrix, k=2, sortv=[1, 2, 3], grp_meth="first", squared=True)
    # F = c² with df (1, 1). The upper tail is the two-sided Cauchy tail at c.
    assert fit["R2"] == 1 and np.isposinf(fit["Fstat"])
    assert fit["pvalue"] == pytest.approx(2 / np.pi * np.arctan(1 / c), rel=2e-14, abs=0)
