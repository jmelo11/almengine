"""Contractual coupons, reset behaviour, pricing and prepayment timing."""

from dataclasses import replace
from datetime import date

import numpy as np
import pytest

from almengine import (
    ConstantPrepaymentFunction,
    ExcessMode,
    Frequency,
    FundingBook,
    LoanAggregator,
    LoanPricer,
    MarketState,
    PaymentStream,
    PlannedVolumeModel,
    RateIndex,
    RepaymentType,
    RolloverTemplate,
    SimulationEngine,
    TimeGrid,
)


def test_opening_book_contains_only_known_rates(config, loans):
    grid = config.time_grid
    fixed, floating, mixed = loans
    book = LoanAggregator(grid).aggregate([fixed, floating, mixed])
    _, floating_cohort, mixed_cohort = book.cohorts.values()
    assert book.n_loans == 3
    assert book.prepayments is None and book.originations is None
    np.testing.assert_array_equal(floating_cohort.client_rate[:3], 0.038)
    np.testing.assert_array_equal(floating_cohort.client_rate[3:], 0)
    np.testing.assert_array_equal(floating_cohort.known_rate_fraction[3:], 0)
    np.testing.assert_array_equal(book.outstanding[1, :18], 200_000)
    np.testing.assert_array_equal(book.redemptions[1, 17], 200_000)
    np.testing.assert_array_equal(mixed_cohort.known_rate_fraction[:12], 1)
    np.testing.assert_array_equal(mixed_cohort.known_rate_fraction[12:], 0)
    with pytest.raises(ValueError, match="unique"):
        LoanAggregator(grid).aggregate([fixed, fixed])


def test_reset_changes_interest_only(config, book, funding_book, templates):
    engine = SimulationEngine.from_config(
        config,
        source_book=book,
        funding_book=funding_book,
        templates=templates,
        excess_mode=ExcessMode.CARRY,
    )
    snapshot = book.redemptions
    floating = book.cohort_keys[1]
    initial_rates = book.cohorts[floating].benchmark_rate.copy()
    projected = engine.run().source_book
    np.testing.assert_array_equal(book.redemptions, snapshot)
    np.testing.assert_array_equal(book.cohorts[floating].benchmark_rate, initial_rates)
    payments = projected.redemptions
    for scenario in payments:
        np.testing.assert_array_equal(scenario, payments[0])
    benchmark = engine.market_state.benchmark_rates[RateIndex.EURIBOR3m]
    expected = np.repeat(benchmark[:, [3, 6]], 3, axis=1)
    np.testing.assert_allclose(projected.cohorts[floating].benchmark_rate[:, 3:9], expected)
    assert np.ptp(projected.accrued_interest[:, 1, 3]) > 0


def test_french_par_pricing_on_actual_dates():
    grid = TimeGrid(date(2026, 1, 1), 1)
    zeros = {m: np.full((1, 13), z) for m, z in [(3, 0.02), (6, 0.03), (7, 0.04)]}
    terms = RolloverTemplate(
        "7M", RepaymentType.FRENCH, RateIndex.NONE, 7, 7, 0, Frequency.QUARTERLY
    )
    market = MarketState(grid, {}, zeros, {7: np.zeros((1, 13))})
    benchmark, premium, monthly = LoanPricer(market, terms, step=0).price(7)

    # A February issue has two quarterly payments and a final one-month stub.
    days = np.array([89, 181, 212])
    fractions = np.array([89, 92, 31]) / 360
    discounts = np.exp(-days * np.array([0.02, 0.03, 0.04]) / 365)
    balances = monthly[0, [0, 3, 6, 7]]
    payments = -np.diff(balances) + balances[:-1] * fractions * benchmark[0, 0]
    np.testing.assert_array_equal(premium, 0)
    np.testing.assert_allclose(payments, 1 / discounts.sum(), rtol=0, atol=1e-13)
    np.testing.assert_allclose(payments @ discounts, 1, rtol=0, atol=1e-13)

    # Reprice the adjusted principal schedule on two non-flat curves to recover LP.
    spreads = {m: np.full((1, 13), z) for m, z in [(3, 0.001), (6, 0.002), (7, 0.004)]}
    funding = replace(market, liquidity_premium_rates=spreads)
    _, premium, monthly = LoanPricer(funding, terms, step=0).price(7)
    balances = monthly[0, [0, 3, 6, 7]]
    principal = -np.diff(balances)
    accrual = balances[:-1] * fractions
    combined = discounts * np.exp(-days * np.array([0.001, 0.002, 0.004]) / 365)
    reference_par = (1 - principal @ discounts) / (accrual @ discounts)
    funding_par = (1 - principal @ combined) / (accrual @ combined)
    np.testing.assert_allclose(premium, funding_par - reference_par, rtol=0, atol=1e-13)


def test_template_cpr_overrides_book_from_next_period(config, book, funding_book, templates):
    config.prepayment_fn = ConstantPrepaymentFunction(0)
    templates[0] = replace(templates[0], prepayment_fn=ConstantPrepaymentFunction(1))
    engine = SimulationEngine.from_config(
        config,
        source_book=book,
        funding_book=funding_book,
        templates=templates,
        excess_mode=ExcessMode.CARRY,
    )
    loans = engine.run().originated_book
    np.testing.assert_array_equal(loans.prepayments[:, :, 0], 0)
    eligible = loans.originations[:, 0, 0] - loans.redemptions[:, 0, 1]
    np.testing.assert_allclose(loans.prepayments[:, 0, 1], eligible)
    np.testing.assert_array_equal(loans.prepayments[:, 1], 0)


def test_stream_pooling_preserves_distinct_reset_days(config, loans):
    loan = loans[1]
    assert loan.rate_conditions.fixing_frequency == RateIndex.EURIBOR3m.tenor
    first = replace(loan.rate_conditions, next_fixing_date=date(2026, 1, 11))
    later = replace(first, next_fixing_date=date(2026, 1, 21))
    loans = [
        replace(loan, identifier="A", rate_conditions=first, amount=40),
        replace(loan, identifier="B", rate_conditions=later, amount=50),
        replace(loan, identifier="C", rate_conditions=first, amount=60),
    ]
    book = LoanAggregator(config.time_grid).aggregate(loans)
    (cohort,) = book.cohorts.values()
    assert cohort.n_loans == 3
    assert len(cohort.streams) == 2
    assert cohort.streams[0].reset_dates[0] == date(2026, 1, 11)
    assert cohort.streams[1].reset_dates[0] == date(2026, 1, 21)
    assert cohort.streams[0].redemption.sum() == 100
    assert cohort.streams[1].redemption.sum() == 50
    assert loans[0].payment_stream.redemption.sum() == 40
    np.testing.assert_allclose(cohort.known_rate_fraction[0], (100 * 10 + 50 * 20) / (150 * 31))


def test_hull_white_fixes_on_the_contractual_date(config, loans):
    """Zero volatility gives the exact Jan 16 to Apr 16 forward from the initial curve."""
    reset = date(2026, 1, 16)
    maturity = date(2026, 4, 16)
    loan = replace(loans[1], maturity_date=maturity)
    loan.rate_conditions.next_fixing_date = reset
    grid = config.time_grid
    config.market_model = replace(config.market_model, volatility=0)
    config.volume = PlannedVolumeModel(np.zeros(grid.n_step))
    config.prepayment_fn = None
    engine = SimulationEngine.from_config(
        config,
        source_book=LoanAggregator(grid).aggregate([loan]),
        funding_book=FundingBook(),
        templates=[],
        excess_mode=ExcessMode.CARRY,
    )
    market = engine.market_state
    assert list(market.fixings) == [reset]
    spot, _ = market.curves_at(0)
    expected = spot.forward_rate(reset, maturity, RateIndex.EURIBOR3m.basis)
    np.testing.assert_allclose(expected, 0.02340889028634674, rtol=0, atol=1e-14)
    result = engine.run()
    (cohort,) = result.source_book.cohorts.values()
    benchmark = cohort.benchmark_rate
    first = (15 * loan.rate_conditions.benchmark_rate + 16 * expected) / 31
    np.testing.assert_allclose(benchmark[:, 0], first, atol=1e-14, rtol=0)
    np.testing.assert_allclose(benchmark[:, 1], expected, atol=1e-14, rtol=0)
    np.testing.assert_allclose(
        result.funding_book.funding_tickets[-1].rate, expected, atol=1e-14, rtol=0
    )


def test_new_lending_uses_monthly_resets_on_quarterly_reports(config):
    """An April issue accrues on the April, May and June fixings during its first quarter."""
    grid = TimeGrid(date(2026, 1, 1), 1, Frequency.QUARTERLY)
    config.time_grid = grid
    config.prepayment_fn = None
    config.volume = PlannedVolumeModel([100, 100, 100, 100])
    terms = RolloverTemplate("1m", RepaymentType.BULLET, RateIndex.EURIBOR1m, 0, 4, 0)
    engine = SimulationEngine.from_config(
        config,
        source_book=LoanAggregator(grid).aggregate([]),
        funding_book=FundingBook(),
        templates=[terms],
        excess_mode=ExcessMode.CARRY,
    )
    market = engine.market_state
    april, may, june = [market.fixing(terms.rate_index, date(2026, m, 1)) for m in (4, 5, 6)]
    expected = (30 * april + 31 * may + 30 * june) / 91
    result = engine.run()
    actual = result.originated_book.cohorts["1m"].benchmark_rate[:, 1]
    np.testing.assert_allclose(actual, expected)
    assert market.shape == (config.n_sim, 4)
    assert result.funding_book.funding_cube.shape[-1] == 5


def test_exact_repayments_drive_both_reporting_and_funding(config, loans):
    """Two payments in one month settle separately even though the report sums them."""
    start = config.time_grid.start_date
    first, second, maturity = date(2026, 1, 8), date(2026, 1, 23), date(2026, 3, 1)
    stream = PaymentStream("fixed", [start, first, second, maturity], np.array([100, 80, 45, 0]))
    loan = replace(
        loans[0], amount=100, start_date=start, maturity_date=maturity, payment_stream=stream
    )
    book = LoanAggregator(config.time_grid).aggregate([loan])
    config.volume = PlannedVolumeModel(np.zeros(config.time_grid.n_step))
    config.prepayment_fn = None
    engine = SimulationEngine.from_config(
        config,
        source_book=book,
        funding_book=FundingBook(),
        templates=[],
        excess_mode=ExcessMode.CARRY,
    )
    result = engine.run()
    np.testing.assert_array_equal(result.source_book.redemptions[0, 0, :3], [55, 45, 0])
    np.testing.assert_array_equal(result.source_book.closing[0, 0, :3], [45, 0, 0])
    np.testing.assert_array_equal(result.source_book.amortization_factor[0, 0, :3], [0.55, 1, 0])
    for tickets in (result.funding_book.funding_tickets, result.funding_book.lp_tickets):
        assert [ticket.maturity_date for ticket in tickets] == [first, second, maturity]
        np.testing.assert_array_equal([ticket.amount[0] for ticket in tickets], [20, 35, 45])


def test_repayment_amounts_follow_the_stream(config, loans):
    """Changing a balance before simulation changes the report and both funding legs."""
    start = config.time_grid.start_date
    first, last = config.time_grid.bucket_dates[:2]
    payments = PaymentStream("fixed", [start, first, last], np.array([100.0, 80.0, 0.0]))
    loan = replace(
        loans[0], amount=100, start_date=start, maturity_date=last, payment_stream=payments
    )
    book = LoanAggregator(config.time_grid).aggregate([loan])
    (cohort,) = book.cohorts.values()
    (stream,) = cohort.streams
    np.testing.assert_array_equal(book.redemptions[0, :2], [20, 80])
    stream.outstanding[1] = 65
    np.testing.assert_array_equal(book.redemptions[0, :2], [35, 65])
    benchmark, liquidity = FundingBook.requirements(cohort.streams, start, 0)
    assert benchmark == liquidity == {first: 35, last: 65}
