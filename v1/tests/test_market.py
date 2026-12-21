"""Independent checks of curve interpolation and the Hull–White distribution."""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from almengine import Curve, Frequency, RateIndex, TimeGrid


def test_discount_interpolation_and_simple_forward():
    curve = Curve(date(2026, 1, 1), [date(2027, 1, 1)], np.array([[0.02], [-0.01]]))
    rates = np.array([0.02, -0.01])
    start, end = date(2026, 7, 1), date(2027, 1, 1)
    np.testing.assert_array_equal(curve.discount_factor(curve.as_of), 1)
    np.testing.assert_allclose(curve.discount_factor(start), np.exp(-rates * 181 / 365))
    np.testing.assert_allclose(
        curve.forward_rate(start, end), np.expm1(rates * 184 / 365) * 360 / 184
    )
    with pytest.raises(ValueError, match="covers"):
        curve.discount_factor(date(2027, 1, 2))


def test_seed_and_basis_against_single_reference(config):
    model = config.market_model
    grid = config.time_grid
    market = model.simulate(grid, 7, seed=2)
    reference = market.benchmark_rates[RateIndex.EURIBOR3m]
    assert reference.shape == (7, grid.n_step + 1)
    assert np.ptp(reference[:, 0]) == 0
    assert np.ptp(reference[:, -1]) > 0
    repeated = model.simulate(grid, 7, seed=2)
    np.testing.assert_array_equal(reference, repeated.benchmark_rates[RateIndex.EURIBOR3m])
    for index, spread in model.basis_spreads.items():
        np.testing.assert_allclose(
            market.benchmark_rates[index] - reference, spread, atol=1e-16, rtol=0
        )
    for m, rate in model.liquidity_premium_rates.items():
        np.testing.assert_array_equal(market.liquidity_premium_rates[m], rate)
    for m in (1, 3, 6, 12, 24):
        np.testing.assert_allclose(
            market.zero_rates[m][:, 0], model.zero_rates[m], atol=2e-15, rtol=0
        )


def test_deterministic_roll_on_leap_day(config):
    grid = TimeGrid(date(2024, 1, 31), 1)
    model = replace(config.market_model, volatility=0, zero_rates={1: 0.02, 4: 0.03, 24: 0.04})
    market = model.simulate(grid, 2, seed=1)
    # From 29 February to 31 May, the 3M discount is the ratio of two spot discounts.
    discount = np.exp((-0.03 * 121 + 0.02 * 29) / 365)
    curve, _ = market.curves_at(1)
    np.testing.assert_allclose(curve.discount_factor(date(2024, 5, 31)), discount)
    forward = (1 / discount - 1) * 360 / 92
    np.testing.assert_allclose(market.benchmark_rates[RateIndex.EURIBOR3m][:, 1], forward)


@pytest.mark.parametrize("speed", [0.0, 0.35])
def test_one_year_bond_moments(config, speed):
    # For a flat initial curve, the one-year rate at t=1 is normal.
    # This checks both the deterministic convexity term and the random factor.
    model = replace(
        config.market_model, zero_rates={24: 0.03}, mean_reversion=speed, volatility=0.04
    )
    grid = TimeGrid(date(2025, 1, 1), 1, Frequency.QUARTERLY)
    count = 20_000
    market = model.simulate(grid, count, seed=52)
    rates = market.zero_rates[12][:, -1]
    loading = (1 - np.exp(-speed)) / speed if speed else 1
    variance = 0.04**2 * ((1 - np.exp(-2 * speed)) / (2 * speed) if speed else 1)
    mean = 0.03 + 0.5 * (0.04**2 * loading**3 + variance * loading**2)
    std = loading * np.sqrt(variance)
    # Five standard errors for the sample mean and standard deviation.
    assert abs(rates.mean() - mean) < 5 * std / np.sqrt(count)
    assert abs(rates.std() - std) < 5 * std / np.sqrt(2 * count)


def test_invalid_curve_and_basis(config):
    model = config.market_model
    with pytest.raises(ValueError, match="initial zero curve"):
        replace(model, zero_rates={24: 0.03}).simulate(config.time_grid, 1)
    with pytest.raises(ValueError, match="other than the reference"):
        replace(model, basis_spreads={model.reference_index: 0.001})
    with pytest.raises(ValueError, match="nonnegative"):
        replace(model, volatility=-0.1)


def test_index_owns_tenor_and_day_count(config):
    for months in (1, 3, 6, 12):
        index = RateIndex(f"euribor{months}m")
        assert index.tenor == months
        assert index.basis == 1 / 360
        assert index.name == f"EURIBOR{months}m"

    # A loan accrual basis of ACT/365 must leave the Euribor fixing unchanged.
    market = config.market_model.simulate(replace(config.time_grid, basis=1 / 365), 2, seed=2)
    spot, _ = market.curves_at(0)
    expected = spot.forward_rate(date(2026, 1, 1), date(2026, 4, 1), 1 / 360)
    np.testing.assert_allclose(market.benchmark_rates[RateIndex.EURIBOR3m][:, 0], expected)


def test_intervening_fixings_share_the_reporting_path(config):
    """The same event calendar must produce the same path under different report frequencies."""
    start = date(2024, 1, 31)
    monthly = TimeGrid(start, 1)
    quarterly = TimeGrid(start, 1, Frequency.QUARTERLY)
    model = config.market_model
    baseline = model.simulate(monthly, 4, seed=72)
    dates = [*reversed(monthly.bucket_dates), date(2024, 2, 29)]
    market = model.simulate(quarterly, 4, seed=72, fixing_dates=dates)
    assert len(market.fixings) == 8
    for index, paths in baseline.benchmark_rates.items():
        np.testing.assert_array_equal(market.benchmark_rates[index], paths[:, ::3])
        for column, day in enumerate(monthly.bucket_dates, start=1):
            np.testing.assert_array_equal(market.fixing(index, day), paths[:, column])
    with pytest.raises(ValueError, match="Missing euribor3m fixing on 2024-02-15"):
        market.fixing(RateIndex.EURIBOR3m, date(2024, 2, 15))
