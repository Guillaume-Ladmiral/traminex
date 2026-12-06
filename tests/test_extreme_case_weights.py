"""Normalized estimates must survive common finite rescaling of case weights."""

import numpy as np
import pytest

import traminex as tx
from traminex.distances.costs import (
    trate_substitution_matrix,
    trate_substitution_matrix_timevarying,
)


@pytest.mark.parametrize("scale", [1.0, 1e305, 1e308])
def test_scale_invariance_and_float64_count_contract(scale):
    x = tx.seqdef([list("AB"), list("AA"), list("BA"), list("BB")], weights=[scale] * 3 + [0])
    frequencies = np.array([[2 / 3, 1 / 3], [2 / 3, 1 / 3]])
    stats = tx.seqstatd(x)
    np.testing.assert_allclose(stats["Frequencies"], frequencies)
    np.testing.assert_allclose(
        stats["Entropy"], -np.sum(frequencies * np.log2(frequencies), axis=1)
    )
    np.testing.assert_equal(stats["ValidStates"], [3 * scale, 3 * scale])
    assert stats.nbseq == 3 * scale
    rates = [[0.5, 0.5], [1, 0]]
    np.testing.assert_allclose(tx.seqtrate(x), rates)
    np.testing.assert_allclose(tx.seqtrate(x, time_varying=True).values[:, :, 0], rates)
    np.testing.assert_equal(np.asarray(tx.seqtrate(x, count=True)), [[scale, scale], [scale, 0]])
    # Two counts can overflow in one cell while the conditional is still certain.
    y = tx.seqdef([list("AA"), list("AA"), list("BB")], weights=[scale] * 3)
    np.testing.assert_equal(np.asarray(tx.seqtrate(y, count=True)), [[2 * scale, 0], [0, scale]])
    np.testing.assert_equal(np.asarray(tx.seqtrate(y)), np.eye(2))
    unit = x.copy()
    unit.weights = [1.0, 1.0, 1.0, 0.0]
    for method in ("TRATE", "INDELS", "INDELSLOG", "FUTURE"):
        np.testing.assert_allclose(tx.seqcost(x, method)["sm"], tx.seqcost(unit, method)["sm"])
    for cost in (trate_substitution_matrix, trate_substitution_matrix_timevarying):
        np.testing.assert_allclose(
            cost(x.data, weights=x.weights), cost(x.data, weights=unit.weights)
        )


def test_local_denominator_with_exponent_extremes():
    # Scaling by the global maximum would erase the only B transition.
    x = tx.seqdef([list("AA"), list("AA"), list("BA")], weights=[1e308, 1e308, 1e-308])
    np.testing.assert_equal(np.asarray(tx.seqtrate(x)), [[1, 0], [1, 0]])


@pytest.mark.parametrize("scale", [1.0, 1e305, 1e308])
def test_weighted_means_percentages_and_pattern_proportions(scale):
    x = tx.seqdef([list("AB"), list("AA"), list("BA")], weights=[scale] * 3)
    mean = tx.seqmeant(x, serr=True)
    np.testing.assert_allclose(mean["Mean"], [4 / 3, 2 / 3])
    np.testing.assert_allclose(mean["Var"], [1 / 3, 1 / 3])
    np.testing.assert_allclose(mean["SE"], np.sqrt((1 / 9) / scale), rtol=1e-12, atol=0)
    overall = tx.seqstatf(x)
    np.testing.assert_allclose(overall["Percent"], [200 / 3, 100 / 3])
    np.testing.assert_equal(overall["Freq"].to_numpy(), [4 * scale, 2 * scale])
    patterns = tx.seqtab(x)
    np.testing.assert_allclose(patterns["prop"], np.full(3, 1 / 3))
    np.testing.assert_allclose(patterns["cumprop"], [1 / 3, 2 / 3, 1])
    modal = tx.seqmodst(x)
    np.testing.assert_allclose(modal.frequencies_, [2 / 3, 2 / 3])
    assert modal.nbseq_ == 3 * scale


def test_seqtab_refuses_unrepresentable_representative_weight():
    x = tx.seqdef([list("AA"), list("AA"), list("BB")], weights=[1e308] * 3)
    with pytest.raises(OverflowError, match="representative.*rescale"):
        tx.seqtab(x)
    # The requested rank has a representable absolute count.
    table = tx.seqtab(x, idxs=[2])
    np.testing.assert_allclose(table["prop"], [1 / 3])
    np.testing.assert_equal(table.attrs["representatives"].weights, [1e308])


def test_global_entropy_and_transition_heatmap_share_finite_probability_contract():
    from traminex.stats_basic import _transition_count_matrix

    x = tx.seqdef([list("AB"), list("AA"), list("BA")], weights=[1e308] * 3)
    p = np.array([2 / 3, 1 / 3])
    assert tx.entropy(x) == pytest.approx(-sum(p * np.log2(p)))
    np.testing.assert_equal(_transition_count_matrix(x, normalize=True), [[0.5, 0.5], [1, 0]])


@pytest.mark.parametrize("scale", [1.0, 1e308])
def test_log_probability_uses_normalized_global_frequencies(scale):
    x = tx.seqdef([list("AB"), list("AA"), list("BA")], weights=[scale] * 3)
    expected = -np.log([2 / 9, 4 / 9, 2 / 9])
    actual = tx.seqlogp(x, prob="freq", time_varying=False, begin="global.freq")
    np.testing.assert_allclose(actual, expected)


@pytest.mark.parametrize("major", [4.0, 1e308])
@pytest.mark.parametrize(
    "model,varying", [("freq", True), ("freq", False), ("trate", True), ("trate", False)]
)
@pytest.mark.parametrize("begin", ["freq", "global.freq"])
def test_fitted_positive_mass_survives_until_log_evaluation(major, model, varying, begin):
    from decimal import Decimal

    tiny = np.nextafter(0.0, 1.0)
    x = tx.seqdef([list("AA"), list("AB"), list("BB"), list("CC")], weights=[major, tiny, tiny, 0])
    expected_loss = float(Decimal.from_float(major).ln() - Decimal.from_float(tiny).ln())
    # A is effectively certain. B occurs once at the first position, twice at the
    # second, and three times among both. The rare A->B has one unit of tiny mass.
    first_b = expected_loss if begin == "freq" else expected_loss - np.log(1.5)
    if model == "freq":
        second_b = expected_loss - np.log(2.0 if varying else 1.5)
        expected = [0.0, second_b, first_b + second_b, 0.0]
    else:
        expected = [0.0, expected_loss, first_b, 0.0]
    np.testing.assert_allclose(
        tx.seqlogp(x, prob=model, time_varying=varying, begin=begin),
        expected,
        rtol=2e-14,
        atol=1e-14,
    )


@pytest.mark.parametrize("scale", [np.nextafter(0.0, 1.0), 1.0, 1e308])
@pytest.mark.parametrize("normalized", [False, True])
def test_turbulence_summaries_average_case_scores_at_finite_weight_scales(scale, normalized):
    x = tx.seqdef([list("AAAA"), list("ABAB"), list("AABB")], weights=[scale] * 3)
    proxy = tx.seqtransn_count(x, normalized=normalized).mean()
    exact = tx.seqST(x, norm=normalized).mean()
    np.testing.assert_allclose(tx.turbulence_proxy(x, normalized=normalized), proxy)
    np.testing.assert_allclose(tx.turbulence_exact(x, norm=normalized), exact)


def test_turbulence_distinguishes_zero_mass_from_a_missing_score():
    x = tx.seqdef([[None, None], ["A", "B"]], weights=[0, 4])
    assert np.isnan(tx.seqST(x, norm=True)[0])
    assert tx.turbulence_exact(x) == 1
    x.weights = [1, 4]
    assert np.isnan(tx.turbulence_exact(x))
    x.weights = [0, 0]
    assert tx.turbulence_exact(x) == tx.turbulence_proxy(x) == 0


@pytest.mark.parametrize("scale", [np.nextafter(0.0, 1.0), 1e308])
@pytest.mark.parametrize("rand_weight_type", [1, 2])
def test_polyad_sampling_and_observation_weights_support_extreme_scales(scale, rand_weight_type):
    first = tx.seqdef([list("AA"), list("AB"), list("BA")], weights=[1, 1, 0])
    second = tx.seqdef([list("AB"), list("BA"), list("BB")], weights=[1, 1, 0])
    kwargs = dict(a=1, T=14, s=42, method="HAM", rand_weight_type=rand_weight_type)
    expected = tx.seqpolyads([first, second], **kwargs)
    first.weights = second.weights = [scale, scale, 0]
    actual = tx.seqpolyads([first, second], **kwargs)
    for key in expected:
        np.testing.assert_allclose(actual[key], expected[key], equal_nan=True)
    first.weights = second.weights = [0, 0, 0]
    with pytest.raises(ValueError):
        tx.seqpolyads([first, second], **kwargs)


def test_seqimplic_large_counts_keep_continuity_and_nonzero_residuals():
    scale = 1e308
    x = tx.seqdef([list("AA"), list("AB"), list("BA"), list("BB")], weights=[scale] * 4)
    # Two groups of size 2w. Every expected cross-cell is w and the
    # adjusted standard deviation is sqrt(w)/2; correction is 1/2.
    expected = np.array([[[-2e154, 1e-154], [2e154, 1e-154]], [[2e154, 1e-154], [-2e154, 1e-154]]])
    np.testing.assert_allclose(
        tx.seqimplic(x, ["u", "u", "v", "v"]).indices, expected, rtol=2e-14, atol=0.0
    )


@pytest.mark.parametrize("time_varying", [False, True])
def test_seqmd_mean_channel_costs_do_not_overflow_before_division(time_varying):
    x = tx.seqdef([list("AA"), list("AB"), list("BA")])
    cost = np.array([[0.0, 2.0], [2.0, 0.0]])
    if time_varying:
        cost = np.repeat(cost[:, :, None], 2, axis=2)
    kwargs = dict(what="cost", sm=[cost, cost], indel=[1.0, 1.0], link="mean")
    scaled = tx.seqMD([x, x], cweight=[1e308] * 2, **kwargs)
    expected = tx.seqMD([x, x], cweight=[1.0] * 2, **kwargs)
    np.testing.assert_array_equal(scaled["sm"], expected["sm"])
    assert scaled["indel"] == expected["indel"]
    np.testing.assert_array_equal(scaled["cweight"], [1e308] * 2)


def test_subnormal_case_weights_preserve_mean_state_proportions():
    x = tx.seqdef([list("AAB"), list("ABA"), list("AAA")], weights=[np.nextafter(0.0, 1.0)] * 3)
    np.testing.assert_allclose(tx.seqmeant(x, prop=True)["Mean"], [7 / 9, 2 / 9])


@pytest.mark.parametrize("scale", [1e154, 1e308])
def test_domain_association_keeps_effect_size_and_raw_statistic_scale(scale):
    x = tx.seqdef([list("AA"), list("BB"), list("AA")], weights=[scale] * 3)
    result = tx.seqdomassoc([x, x], struct_zero=False, cross_table=True)
    row = result.iloc[0]
    assert row["v"] == pytest.approx(1.0)
    assert row["p(v)"] == row["p(LRT)"] == 0.0
    unit_lrt = 2 * (4 * np.log(1.5) + 2 * np.log(3.0))
    expected_lrt = float(np.longdouble(unit_lrt) * scale)
    np.testing.assert_allclose(row["LRT"], expected_lrt)
    table = result.attrs["cross_tables"]["Dom1_with_Dom2"]
    expected_diag = np.array([4, 2], dtype=np.longdouble) * scale
    with np.errstate(over="ignore"):
        np.testing.assert_array_equal(table, np.diag(expected_diag.astype(float)))


def test_seqimplic_keeps_local_margins_at_mixed_exponents():
    tiny = np.nextafter(0.0, 1.0)
    x = tx.seqdef([["A"], ["B"], ["A"], ["B"]], weights=[1e308, tiny, 0, 1])
    result = tx.seqimplic(x, ["u", "u", "v", "v"]).indices[:, :, 0]
    np.testing.assert_allclose(result, [[-5e153, 1.5e154], [1.5e154, -5e153]], rtol=2e-14, atol=0)
    x.weights = [1e154, 1e154, 1, 1]
    independent = tx.seqimplic(x, ["u", "u", "v", "v"]).indices[:, :, 0]
    np.testing.assert_allclose(independent, np.full((2, 2), np.sqrt(0.5)), rtol=2e-14, atol=0)


def test_domain_likelihood_retains_small_cells_beside_dominant_margin():
    weights = [1e308, np.nextafter(0.0, 1.0), 0, 1]
    first = tx.seqdef([["A"], ["A"], ["B"], ["B"]], weights=weights)
    second = tx.seqdef([["A"], ["B"], ["A"], ["B"]], weights=weights)
    row = tx.seqdomassoc([first, second], struct_zero=False).iloc[0]
    # The two almost-empty off-diagonal cells contribute 2 to the deviance
    # each and the unit cell contributes 2 * (log(1e308) - 1).
    assert row["LRT"] == pytest.approx(2 * (1 + np.log(1e308)), rel=2e-14)
    assert row["v"] == pytest.approx(1.0)


def test_domain_contingency_statistic_accepts_an_integer_table():
    from traminex.domassoc import _independence_lrt_pearson

    table = np.array([[1, 2], [2, 1]], dtype=int)
    likelihood, pearson, degrees = _independence_lrt_pearson(table, False)
    assert likelihood == pytest.approx(4 * np.log(2 / 3) + 8 * np.log(4 / 3))
    assert pearson == pytest.approx(2 / 3)
    assert degrees == 1
