"""TX-AUD-20261005-017: self distances never enter weighted discrepancy.

The TraMineR inertia kernels accumulate only pairs with j > i. Expectations
below are hand sums for distances 1, 2, 3 and case weights 1, 2, 3, also
scaled by 1/4 to exercise fractional weights. The pinned R probe independently
confirms variance 26/36 and centres (11, 17, 11)/18.
"""

from __future__ import annotations

import numpy as np
import pytest

from traminex.diss import disscenter, dissvar, weighted_inertia, weighted_pairwise_sum

DIAGONALS = [0.0, 7.0, np.nan, np.inf, 1e200]


def _distances(diagonal):
    distances = np.array([[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]])
    np.fill_diagonal(distances, diagonal)
    return distances


@pytest.mark.parametrize("diagonal", DIAGONALS)
@pytest.mark.parametrize(
    "weights,pair_sum,inertia",
    [([1.0, 2.0, 3.0], 26.0, 26 / 6), ([0.25, 0.5, 0.75], 26 / 16, 26 / 24)],
)
def test_weighted_sum_and_inertia_ignore_self_distances(diagonal, weights, pair_sum, inertia):
    distances = _distances(diagonal)
    original = distances.copy()
    assert weighted_pairwise_sum(distances, weights=weights) == pytest.approx(pair_sum)
    assert weighted_inertia(distances, weights=weights) == pytest.approx(inertia)
    np.testing.assert_array_equal(distances, original)


@pytest.mark.parametrize("diagonal", DIAGONALS)
@pytest.mark.parametrize("weights", [[1.0, 2.0, 3.0], [0.25, 0.5, 0.75]])
@pytest.mark.parametrize("squared,expected", [(False, 26 / 36), (True, 68 / 36)])
def test_weighted_variance_ignores_self_distances(diagonal, weights, squared, expected):
    distances = _distances(diagonal)
    original = distances.copy()
    # R silently overflows when squaring a huge diagonal before its C kernel
    # ignores the resulting Inf; this test concerns the analytical result.
    with np.errstate(over="ignore"):
        assert dissvar(distances, weights=weights, squared=squared) == pytest.approx(expected)
    np.testing.assert_array_equal(distances, original)


@pytest.mark.parametrize("diagonal", DIAGONALS)
@pytest.mark.parametrize(
    "indices,pair_sum,inertia",
    [([0, 2], 6.0, 1.5), ([2, 0], 6.0, 1.5), ([1], 0.0, 0.0), ([], 0.0, 0.0)],
)
def test_subset_inertia_ignores_self_distances(diagonal, indices, pair_sum, inertia):
    distances = _distances(diagonal)
    distances.setflags(write=False)
    assert weighted_pairwise_sum(distances, indices, [1.0, 2.0, 3.0]) == pytest.approx(pair_sum)
    assert weighted_inertia(distances, indices, [1.0, 2.0, 3.0]) == pytest.approx(inertia)


@pytest.mark.parametrize("diagonal", DIAGONALS)
@pytest.mark.parametrize("weights", [[1.0, 2.0, 3.0], [0.25, 0.5, 0.75]])
@pytest.mark.parametrize(
    "squared,expected",
    [(False, [11 / 18, 17 / 18, 11 / 18]), (True, [4 / 9, 25 / 9, 16 / 9])],
)
def test_group_centres_ignore_self_distances(diagonal, weights, squared, expected):
    distances = _distances(diagonal)
    original = distances.copy()
    with np.errstate(over="ignore"):
        result = disscenter(distances, weights=weights, squared=squared)
    np.testing.assert_allclose(result, expected, rtol=0, atol=1e-14)
    np.testing.assert_array_equal(distances, original)


@pytest.mark.parametrize("diagonal", DIAGONALS)
@pytest.mark.parametrize("weights", [[1.0, 2.0, 3.0], [0.25, 0.5, 0.75]])
def test_grouped_centres_and_singletons_ignore_self_distances(diagonal, weights):
    distances = _distances(diagonal)
    distances.setflags(write=False)
    result = disscenter(distances, group=["a", "a", "b"], weights=weights)
    np.testing.assert_allclose(result, [4 / 9, 1 / 9, 0.0], rtol=0, atol=1e-14)


@pytest.mark.parametrize("diagonal", DIAGONALS)
@pytest.mark.parametrize("weights", [[1.0, 2.0, 3.0], [0.25, 0.5, 0.75]])
def test_all_centres_ignore_self_distances(diagonal, weights):
    distances = _distances(diagonal)
    distances.setflags(write=False)
    result = disscenter(distances, group=["a", "a", "b"], weights=weights, allcenter=True)
    assert list(result.columns) == ["a", "b"]
    np.testing.assert_allclose(
        result.to_numpy(), [[4 / 9, 2.0], [1 / 9, 3.0], [22 / 9, 0.0]], rtol=0, atol=1e-14
    )


@pytest.mark.parametrize("diagonal", DIAGONALS)
def test_medoid_selection_ignores_self_distances(diagonal):
    distances = _distances(diagonal)
    distances.setflags(write=False)
    assert disscenter(distances, weights=[1.0, 2.0, 3.0], medoids_index="first") == 0
    np.testing.assert_array_equal(
        disscenter(distances, weights=[1.0, 2.0, 3.0], medoids_index="all"), [0, 2]
    )
    assert disscenter(
        distances, group=["a", "a", "b"], weights=[1.0, 2.0, 3.0], medoids_index="first"
    ) == {"a": 1, "b": 2}


@pytest.mark.parametrize("off_diagonal", [np.nan, np.inf])
@pytest.mark.parametrize("function", [weighted_pairwise_sum, weighted_inertia, dissvar])
def test_nonfinite_off_diagonal_is_preserved(off_diagonal, function):
    distances = _distances(0.0)
    distances[0, 1] = distances[1, 0] = off_diagonal
    result = function(distances, weights=[1.0, 2.0, 3.0])
    if np.isnan(off_diagonal):
        assert np.isnan(result)
    else:
        assert np.isposinf(result)


@pytest.mark.parametrize("function", [weighted_pairwise_sum, weighted_inertia, dissvar])
def test_zero_weight_does_not_hide_infinite_off_diagonal(function):
    distances = _distances(0.0)
    distances[0, 1] = distances[1, 0] = np.inf
    assert np.isnan(function(distances, weights=[0.0, 2.0, 3.0]))


def test_unweighted_variance_keeps_r_whole_matrix_shortcut():
    # TraMineR's weights=NULL branch includes the diagonal in sum(diss).
    assert dissvar(_distances(2.0)) == pytest.approx(1.0)


@pytest.mark.parametrize("scale", [1.0, 1e305, 1e308, 1e-305])
def test_relative_discrepancy_and_centres_keep_finite_pair_weights(scale):
    points = np.array([0, 1, 2, 3, 7, 10])
    matrix = np.abs(points[:, None] - points) / 10
    weights = np.full(6, scale)
    # The fifteen unordered distances sum to 6.9. The contribution of
    # each case is its row sum / 6, less half the mean contribution.
    assert dissvar(matrix, weights) == pytest.approx(6.9 / 36)
    assert weighted_inertia(matrix, weights=weights) / scale == pytest.approx(6.9 / 6)
    np.testing.assert_allclose(disscenter(matrix, weights=weights), matrix.mean(axis=1) - 6.9 / 36)
    groups = np.array([0, 0, 0, 1, 1, 1])
    expected = np.column_stack(
        [
            matrix[:, groups == g].mean(axis=1)
            - matrix[np.ix_(groups == g, groups == g)].mean() / 2
            for g in (0, 1)
        ]
    )
    np.testing.assert_allclose(
        disscenter(matrix, groups, allcenter=True, weights=weights), expected
    )


@pytest.mark.parametrize("scale", [1.0, 1e305, 1e308, 1e-305])
def test_association_preserves_weighted_frequency_degrees_of_freedom(scale):
    from traminex import dissassoc

    points = np.array([0, 1, 2, 3, 7, 10])
    matrix = np.abs(points[:, None] - points) / 10
    groups = [0, 0, 0, 1, 1, 1]
    result = dissassoc(matrix, groups, weights=np.full(6, scale), weight_permutation="group", R=1)
    residual = (0.4 + 1.4) / 3
    explained = 6.9 / 6 - residual
    assert result.stat.loc["Pseudo R2", "t0"] == pytest.approx(explained / (6.9 / 6))
    np.testing.assert_allclose(result.groups["discrepancy"], [0.4 / 9, 1.4 / 9, 6.9 / 36])
    assert result.anova_table.loc["Exp", "SS"] / scale == pytest.approx(explained)
    # Absolute weights enter the frequency degrees of freedom.
    df = 6 * np.longdouble(scale) - 2
    observed = result.stat.loc["Pseudo F", "t0"]
    assert float(observed / df) == pytest.approx(explained / residual)


@pytest.mark.parametrize("weighted_ranks", [False, True])
@pytest.mark.parametrize("scale", [1e150, 1e305])
def test_extreme_weight_domain_correlations_match_direct_pair_formula(weighted_ranks, scale):
    from scipy.stats import rankdata, t

    from traminex import dissdomassoc

    x = np.array([0, 1, 3, 7, 15, 31])
    y = x[[3, 1, 4, 2, 5, 0]]
    matrices = [np.abs(z[:, None] - z) for z in (x, y)]
    pairs = np.triu_indices(6, 1)
    raw = [m[pairs] for m in matrices]
    result = dissdomassoc(matrices, weights=np.full(6, scale), what="all", w_rank=weighted_ranks)
    for name, vectors in [("Pearson", raw), ("Spearman", [rankdata(v) for v in raw])]:
        expected = np.corrcoef(*vectors)[0, 1]
        assert result[name][0, 1] == pytest.approx(expected)
        p = 2 * t.sf(abs(expected) * np.sqrt(13 / (1 - expected**2)), 13)
        assert result["p." + name.lower()][0, 1] == pytest.approx(p)


def test_replicating_extreme_counts_only_materialises_random_draws():
    from traminex import dissassoc

    points = np.array([0, 1, 2, 3, 7, 10])
    matrix = np.abs(points[:, None] - points) / 10
    group = [0, 0, 0, 1, 1, 1]
    weights = np.full(6, 1e305)
    expected = dissassoc(matrix, group, weights=weights, R=1, weight_permutation="group")
    observed = dissassoc(matrix, group, weights=weights, R=1)
    np.testing.assert_allclose(observed.perms["t0"], expected.perms["t0"], equal_nan=True)
    assert observed.weight_permutation == "replicate"
    with pytest.raises(ValueError, match="addressable"):
        dissassoc(matrix, group, weights=weights, R=2)


@pytest.mark.parametrize("distance,weight", [(1e30, 1e145), (1e-130, 1e-110)])
def test_combined_distance_and_weight_exponents_preserve_representable_inertia(distance, weight):
    matrix = np.array([[0.0, distance], [distance, 0.0]])
    assert dissvar(matrix, [weight, weight]) / distance == pytest.approx(0.25)
    assert weighted_inertia(matrix, weights=[weight, weight]) / (
        distance * weight
    ) == pytest.approx(0.5)


@pytest.mark.parametrize("fn", [weighted_inertia, weighted_pairwise_sum])
def test_subset_exponent_check_scans_only_the_requested_distances(monkeypatch, fn):
    import traminex.diss as discrepancy

    matrix = np.ones((128, 128))
    members = np.array([11, 47, 109])
    scanned = []
    absolute = np.abs

    def record(array, *args, **kwargs):
        if isinstance(array, np.ndarray) and array.ndim == 2:
            scanned.append(array.size)
        return absolute(array, *args, **kwargs)

    monkeypatch.setattr(discrepancy.np, "abs", record)
    expected = 1.0 if fn is weighted_inertia else 3.0
    assert fn(matrix, indices=members, weights=np.ones(len(matrix))) == expected
    assert scanned and sum(scanned) == members.size**2
