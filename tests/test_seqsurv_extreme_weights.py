"""Risk fractions and Greenwood/IJ uncertainty retain their original case mass."""

import numpy as np
import pytest

import traminex as tx


def _curve(weights):
    sequences = tx.seqdef([list("ABB"), list("AAB"), list("AAA")], weights=weights)
    return tx.seqsurv(sequences).curves["A"]


@pytest.mark.parametrize("mass", [1.0, 1e200, 1e308])
def test_survival_and_greenwood_errors_preserve_finite_conditional_hazards(mass):
    curves = _curve([mass] * 3)
    np.testing.assert_allclose(curves[:, 3], [2 / 3, 1 / 3], rtol=2e-15, atol=0)
    # Both Greenwood standard errors square to 2/(27*mass).
    error = float(np.sqrt(2 / (np.longdouble(27) * mass)))
    np.testing.assert_allclose(curves[:, 4], [error, error], rtol=2e-15, atol=0)
    assert curves[0, 1] == float(3 * np.longdouble(mass))


@pytest.mark.parametrize("mass", [0.5, np.nextafter(0.0, 1.0)])
def test_fractional_case_replication_has_the_same_robust_influence_and_bounds(mass):
    rows = _curve([mass] * 3)
    np.testing.assert_allclose(rows[:, 3], [2 / 3, 1 / 3], rtol=2e-15, atol=0)
    np.testing.assert_allclose(rows[:, 4], np.sqrt(2 / 27), rtol=2e-15, atol=0)
    np.testing.assert_allclose(rows[:, 5:], _curve([0.5] * 3)[:, 5:], rtol=3e-15, atol=0)


def test_tiny_remaining_risk_is_distinct_from_a_true_terminal_event():
    curves = _curve([1e308, 1, 1])
    np.testing.assert_allclose(curves[:, 3], [2e-308, 1e-308], rtol=2e-15, atol=0)
    np.testing.assert_allclose(curves[:, 4], [np.sqrt(2) * 1e-308, 1e-308], rtol=2e-15, atol=0)
    assert np.isfinite(curves[:, 5:]).all()
    terminal = _curve([1e308, 0, 0])
    assert terminal.shape == (1, 7)
    assert terminal[0, 3] == 0
    assert np.isnan(terminal[0, 4:]).all()


def test_tiny_nonzero_jackknife_influences_survive_the_standard_error_norm():
    rows = _curve([0.5, 1e200, 1.0])
    # For the first failure, the two leading influences are +/- 0.5e-200.
    np.testing.assert_allclose(rows[0, 4], np.sqrt(0.5) * 1e-200, rtol=2e-15, atol=0)


@pytest.mark.parametrize("mass", [1e158, 1e180, 1e300])
def test_rare_integer_events_retain_representable_greenwood_errors(mass):
    rows = _curve([1, 3, mass])
    # One event then three events against the same large surviving mass.
    # The accumulated Greenwood errors round to sqrt(1) / mass and sqrt(4) / mass.
    np.testing.assert_allclose(rows[:, 4], [1 / mass, 2 / mass], rtol=2e-15, atol=0)
    np.testing.assert_array_equal(rows[:, 3], [1, 1])
    np.testing.assert_array_equal(rows[:, 5:], [[1, 1], [1, 1]])
