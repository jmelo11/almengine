"""Funding at payment dates, resets, prepayments and final origination."""

from dataclasses import replace
from datetime import date

import numpy as np

from almengine import (
    ConstantPrepaymentFunction,
    Curve,
    ExcessMode,
    FundingBook,
    FundingTicket,
    LoanAggregator,
    MarketState,
    PaymentStream,
    PlannedVolumeModel,
    PrepaymentFunction,
    RateIndex,
    RepaymentType,
    RolloverTemplate,
    SimulationEngine,
    SimulationTemplate,
    TimeGrid,
)


def test_amortization_before_reset_and_offsetting_investment(config, loans):
    # A floating loan pays 20 before reset, leaving 80 to June alongside a fixed 50.
    start = config.time_grid.start_date
    february, march, june = (date(2026, m, 1) for m in (2, 3, 6))
    fixed, floating, _ = loans
    fixed = replace(
        fixed, start_date=start, maturity_date=june, amount=50, repayment_type=RepaymentType.BULLET
    )
    floating.maturity_date = june
    floating.amount = 100
    floating.rate_conditions.next_fixing_date = march
    floating.payment_stream = PaymentStream(
        "floating", [start, february, june], np.array([100, 80, 0])
    )
    book = LoanAggregator(config.time_grid).aggregate([fixed, floating])
    config.volume = PlannedVolumeModel(np.zeros(config.time_grid.n_step))
    config.prepayment_fn = None
    funding_book = FundingBook(
        funding_tickets=[FundingTicket(100, march, 0.04)],
        lp_tickets=[FundingTicket(130, june, 0.002)],
    )
    engine = SimulationEngine.from_config(
        config,
        source_book=book,
        funding_book=funding_book,
        templates=[],
        excess_mode=ExcessMode.CARRY,
    )
    funded = engine.run().funding_book
    original, early, offset, fixed_funding, roll = funded.funding_tickets
    assert original is funding_book.funding_tickets[0] and original.rate == 0.04
    assert (early.maturity_date, offset.maturity_date, fixed_funding.maturity_date) == (
        february,
        march,
        june,
    )
    np.testing.assert_array_equal(early.amount, 20)
    np.testing.assert_array_equal(offset.amount, -20)
    np.testing.assert_array_equal(fixed_funding.amount, 50)
    assert (roll.start_date, roll.maturity_date) == (march, june)
    np.testing.assert_array_equal(roll.amount, 80)
    curve, _ = engine.market_state.curves_at(2)
    np.testing.assert_allclose(roll.rate, curve.forward_rate(march, june))
    assert funded.n_lp_tickets == 2
    assert funded.lp_tickets[0] is funding_book.lp_tickets[0]
    np.testing.assert_allclose(funded.lp_interest[:, 1], 130 * 0.002 * 28 / 360)
    np.testing.assert_array_equal(funded.funding_cube[:, :, 5:], 0)
    assert funding_book.n_funding_tickets == 1
    np.testing.assert_array_equal(engine.run().funding_book.lp_cube, funded.lp_cube)


def test_last_issue_is_funded_beyond_the_forecast(config, templates):
    targets = np.zeros(config.time_grid.n_step)
    targets[-1] = 100
    config.volume = PlannedVolumeModel(targets)
    floating = replace(templates[1], share_of_origination=1)
    engine = SimulationEngine.from_config(
        config,
        source_book=LoanAggregator(config.time_grid).aggregate([]),
        funding_book=FundingBook(),
        templates=[floating],
        excess_mode=ExcessMode.CARRY,
    )
    funding = engine.run().funding_book
    (benchmark,) = funding.funding_tickets
    (premium,) = funding.lp_tickets
    assert benchmark.start_date == premium.start_date == date(2028, 1, 1)
    assert benchmark.maturity_date == date(2028, 4, 1)
    assert premium.maturity_date == date(2029, 7, 1)
    np.testing.assert_array_equal(funding.lp_cube[:, 0, -1], 100)
    np.testing.assert_array_equal(funding.funding_interest, 0)


def test_two_month_loan():
    """A €100 bullet settles on 1 February, accrues for two months and matures on 1 April."""
    short_grid = TimeGrid(date(2026, 1, 1), 1)
    empty = LoanAggregator(short_grid).aggregate([])
    # Choose the zero rates so that a monthly coupon of 3.6% prices at par.
    february = np.log1p(0.036 * 28 / 360)
    march = np.log1p(0.036 * 31 / 360)
    zero_rates = {
        1: np.full((1, 13), february * 365 / 28),
        2: np.full((1, 13), (february + march) * 365 / 59),
    }
    state = MarketState(short_grid, {}, zero_rates, {2: np.zeros((1, 13))})
    terms = RolloverTemplate("2M", RepaymentType.BULLET, RateIndex.NONE, 2, 2, client_margin=0)
    target = np.zeros(state.shape)
    target[0, 0] = 100
    plan = SimulationTemplate(empty, target, state, [terms])
    with np.testing.assert_raises_regex(ValueError, "Scenario 0 on 2026-03-01"):
        SimulationEngine(plan, excess_mode=ExcessMode.RAISE).run()

    carried = SimulationEngine(plan, excess_mode=ExcessMode.CARRY).run()
    loans = carried.originated_book
    np.testing.assert_array_equal(loans.originations[0, 0], target[0])
    np.testing.assert_array_equal(carried.excess_balance[0, :3], [0, 100, 0])
    np.testing.assert_array_equal(loans.redemptions[0, 0, :3], [0, 0, 100])
    np.testing.assert_allclose(loans.accrued_interest[0, 0, :3], [0, 0.28, 0.31])

    # With a constant target and 100% CPR, each new issue survives exactly one bucket.
    full = replace(
        plan,
        volume_evolution=np.full(state.shape, 100.0),
        prepayment_fn=ConstantPrepaymentFunction(1.0),
    )
    prepaid = SimulationEngine(full, excess_mode=ExcessMode.RAISE).run()
    loans = prepaid.originated_book
    np.testing.assert_array_equal(loans.originations, 100)
    np.testing.assert_array_equal(loans.prepayments[0, 0, :3], [0, 100, 100])
    np.testing.assert_array_equal(loans.redemptions, 0)

    # In March the prepaid February loan leaves both April tickets outstanding.
    # An offsetting investment runs to April and the replacement loan runs to May.
    for tickets in (prepaid.funding_book.funding_tickets, prepaid.funding_book.lp_tickets):
        original, offset, replacement = tickets[:3]
        assert original.maturity_date == offset.maturity_date == date(2026, 4, 1)
        assert offset.start_date == replacement.start_date == date(2026, 3, 1)
        assert replacement.maturity_date == date(2026, 5, 1)
        np.testing.assert_array_equal([t.amount[0] for t in tickets[:3]], [100, -100, 100])


def test_mid_month_reset(loans):
    """The January 16 coupon and funding roll use that day’s quotes, before the next close."""
    loan = loans[1]
    loan.maturity_date = date(2026, 3, 1)
    loan.amount = 360
    loan.rate_conditions.client_rate = 0.04
    loan.rate_conditions.benchmark_rate = 0.02
    loan.rate_conditions.next_fixing_date = date(2026, 1, 16)
    local_grid = TimeGrid(date(2026, 1, 1), 1)
    source = LoanAggregator(local_grid).aggregate([loan])
    path = np.full((1, 13), 0.07)
    path[:, 0] = 0.03
    reset = loan.rate_conditions.next_fixing_date
    dates = [loan.maturity_date]
    rates = MarketState(
        local_grid,
        {RateIndex.EURIBOR3m: path},
        {2: path},
        {2: np.zeros_like(path)},
        fixings={reset: {RateIndex.EURIBOR3m: np.array([0.04])}},
        fixing_curves={
            reset: (Curve(reset, dates, np.array([0.045])), Curve(reset, dates, np.array([0.0])))
        },
    )
    plan = SimulationTemplate(source, np.zeros(rates.shape), rates, [])
    projected = SimulationEngine(plan, excess_mode=ExcessMode.CARRY).run()
    first, roll = projected.funding_book.funding_tickets
    assert first.maturity_date == roll.start_date == date(2026, 1, 16)
    assert roll.maturity_date == date(2026, 3, 1)
    np.testing.assert_allclose(roll.rate, np.expm1(0.045 * 44 / 365) * 360 / 44)
    assert projected.funding_book.n_lp_tickets == 1
    # €360 on Actual/360 earns exactly the annual decimal coupon in euros per day.
    np.testing.assert_allclose(
        source.cohorts[source.cohort_keys[0]].known_rate_fraction[0], 15 / 31
    )
    np.testing.assert_allclose(
        projected.source_book.accrued_interest[0, 0, :2], [15 * 0.04 + 16 * 0.06, 28 * 0.06]
    )


def test_funding_forecast_restarts_from_realized_principal(config, loans):
    """The funding forecast changes maturities, while loan CPR changes actual principal."""

    class FundingCPR(PrepaymentFunction):
        def cpr(self, book, *, shape, as_of, forecast_dates, redemptions, market_state):
            assert shape == (2, len(forecast_dates))
            actual = 100 * 0.8 ** (as_of.month - 1)
            np.testing.assert_allclose(redemptions.sum(axis=1), actual)
            np.testing.assert_allclose(redemptions[:, -1], actual)
            # Scenario 0 forecasts 10% in February and 25% in March at spot.
            # In February revise the March forecast to 50%. Scenario 1 forecasts none.
            rates = np.zeros(shape)
            if as_of.month == 1:
                rates[0, :2] = [0.10, 0.25]
            elif as_of.month == 2:
                rates[0, 0] = 0.50
            return 1 - (1 - rates) ** 12

    config.n_sim = 2
    config.prepayment_fn = ConstantPrepaymentFunction(1 - 0.8**12)
    config.volume = PlannedVolumeModel(np.zeros(config.time_grid.n_step))
    loan = replace(loans[1], amount=100, maturity_date=date(2026, 4, 1))
    loan.rate_conditions.next_fixing_date = date(2026, 3, 1)
    book = LoanAggregator(config.time_grid).aggregate([loan])
    opening = FundingBook(prepayment_fn=FundingCPR())
    engine = SimulationEngine.from_config(
        config, source_book=book, funding_book=opening, templates=[], excess_mode=ExcessMode.CARRY
    )
    result = engine.run()
    funded = result.funding_book
    assert funded.prepayment_fn is opening.prepayment_fn
    np.testing.assert_allclose(result.source_book.closing[:, 0, :3], [[80, 64, 0], [80, 64, 0]])

    def by_maturity(tickets, cube, observation):
        principal = np.zeros((2, 3))
        for i, ticket in enumerate(tickets):
            principal[:, ticket.maturity_date.month - 2] += cube[:, i, observation]
        return principal

    # At spot the benchmark is capped by the March reset. LP continues to April.
    np.testing.assert_allclose(
        by_maturity(funded.funding_tickets, funded.funding_cube, 0), [[10, 90, 0], [0, 100, 0]]
    )
    np.testing.assert_allclose(
        by_maturity(funded.lp_tickets, funded.lp_cube, 0), [[10, 22.5, 67.5], [0, 0, 100]]
    )
    # February funding starts from 80 actually outstanding, not the forecast of 90.
    np.testing.assert_allclose(
        by_maturity(funded.lp_tickets, funded.lp_cube, 1), [[0, 40, 40], [0, 0, 80]]
    )
    np.testing.assert_allclose(
        by_maturity(funded.funding_tickets, funded.funding_cube, 2), [[0, 0, 64], [0, 0, 64]]
    )


def test_funding_prepayment_follows_scheduled_amortization(config, loans):
    start, february, march = (date(2026, m, 1) for m in (1, 2, 3))
    stream = PaymentStream("fixed", [start, february, march], np.array([100, 75, 0]))
    loan = replace(
        loans[0], amount=100, start_date=start, maturity_date=march, payment_stream=stream
    )
    book = LoanAggregator(config.time_grid).aggregate([loan])
    config.volume = PlannedVolumeModel(np.zeros(config.time_grid.n_step))
    config.prepayment_fn = None
    funding = FundingBook(prepayment_fn=ConstantPrepaymentFunction(1 - 0.8**12))
    engine = SimulationEngine.from_config(
        config,
        source_book=book,
        funding_book=funding,
        templates=[],
        excess_mode=ExcessMode.CARRY,
    )
    projected = engine.run().funding_book
    # February gets 25 scheduled plus 20% of 75. At close 75 survives and needs funding.
    for cube in projected.funding_cube, projected.lp_cube:
        np.testing.assert_allclose(cube[0, :2, 0], [40, 60])
        np.testing.assert_allclose(cube[:, :, 1].sum(axis=1), 75)


def test_funding_forecast_extends_past_horizon_without_ticket_cubes(config, templates):
    targets = np.zeros(config.time_grid.n_step)
    targets[-1] = 100
    config.volume = PlannedVolumeModel(targets)
    engine = SimulationEngine.from_config(
        config,
        source_book=LoanAggregator(config.time_grid).aggregate([]),
        funding_book=FundingBook(
            prepayment_fn=ConstantPrepaymentFunction(1), store_ticket_cubes=False
        ),
        templates=[replace(templates[1], share_of_origination=1)],
        excess_mode=ExcessMode.CARRY,
    )
    funded = engine.run().funding_book
    assert funded.funding_cube is None and funded.lp_cube is None
    for tickets in funded.funding_tickets, funded.lp_tickets:
        (ticket,) = tickets
        assert ticket.start_date == date(2028, 1, 1)
        assert ticket.maturity_date == date(2028, 2, 1)
        np.testing.assert_array_equal(ticket.amount, 100)
    np.testing.assert_array_equal(funded.funding_interest, 0)


def test_matching_cpr_needs_no_trades_after_spot(config, loans):
    """Rolling the same CPR forecast forward must not trade numerical noise."""
    start = config.time_grid.start_date
    loan = replace(loans[0], start_date=start, repayment_type=RepaymentType.BULLET)
    config.volume = PlannedVolumeModel(np.zeros(config.time_grid.n_step))
    engine = SimulationEngine.from_config(
        config,
        source_book=LoanAggregator(config.time_grid).aggregate([loan]),
        funding_book=FundingBook(prepayment_fn=ConstantPrepaymentFunction(0.05)),
        templates=[],
        excess_mode=ExcessMode.CARRY,
    )
    funding = engine.run().funding_book
    for tickets in funding.funding_tickets, funding.lp_tickets:
        assert [t.maturity_date for t in tickets] == config.time_grid.bucket_dates
        assert all(t.start_date == start for t in tickets)


def test_opening_loans_can_outlive_the_market_paths(config, loans):
    """Two loans with the same fixing calendar mature on opposite sides of the horizon."""
    grid = TimeGrid(date(2026, 1, 1), 1)
    config.time_grid = grid
    config.volume = PlannedVolumeModel(np.zeros(grid.n_step))
    config.prepayment_fn = None
    long = replace(loans[1], amount=75)
    short = replace(long, identifier="short", maturity_date=date(2026, 6, 12), amount=25)
    book = LoanAggregator(grid).aggregate([long, short])
    np.testing.assert_array_equal(book.outstanding[0, :6], 100)
    np.testing.assert_array_equal(book.outstanding[0, 6:], 75)
    assert book.redemptions[0].sum() == 25
    assert book.closing[0, -1] == 75
    engine = SimulationEngine.from_config(
        config,
        source_book=book,
        funding_book=FundingBook(prepayment_fn=ConstantPrepaymentFunction(0)),
        templates=[],
        excess_mode=ExcessMode.CARRY,
    )
    funding = engine.run().funding_book
    assert [t.maturity_date for t in funding.lp_tickets] == [
        short.maturity_date,
        long.maturity_date,
    ]
    last = funding.funding_tickets[-1]
    assert (last.start_date, last.maturity_date) == (date(2027, 1, 1), date(2027, 4, 1))
    np.testing.assert_array_equal(last.amount, 75)
    for cube in funding.funding_cube, funding.lp_cube:
        np.testing.assert_array_equal(cube[0, :, 1:].sum(axis=0), book.closing[0])


def test_ticket_history_is_optional_for_funding_costs(config, book, funding_book, templates):
    funding_book.prepayment_fn = ConstantPrepaymentFunction(0.03)
    engine = SimulationEngine.from_config(
        config,
        source_book=book,
        funding_book=funding_book,
        templates=templates,
        excess_mode=ExcessMode.CARRY,
    )
    full = engine.run().funding_book
    funding_book.store_ticket_cubes = False
    compact = engine.run().funding_book
    assert compact.funding_cube is None and compact.lp_cube is None
    assert compact.n_funding_tickets == full.n_funding_tickets
    assert compact.n_lp_tickets == full.n_lp_tickets
    np.testing.assert_array_equal(compact.funding_interest, full.funding_interest)
    np.testing.assert_array_equal(compact.lp_interest, full.lp_interest)


def test_reset_includes_payments_already_settled_during_the_month(config, loans):
    """The January reset follows a partial repayment and precedes any February prepayment."""
    start = config.time_grid.start_date
    payment, reset = date(2026, 1, 10), date(2026, 1, 16)
    february, march = date(2026, 2, 1), date(2026, 3, 1)
    stream = PaymentStream("floating", [start, payment, march], np.array([100, 70, 0]))
    loan = replace(loans[1], amount=100, maturity_date=march, payment_stream=stream)
    loan.rate_conditions.next_fixing_date = reset
    config.volume = PlannedVolumeModel(np.zeros(config.time_grid.n_step))
    config.prepayment_fn = None
    engine = SimulationEngine.from_config(
        config,
        source_book=LoanAggregator(config.time_grid).aggregate([loan]),
        funding_book=FundingBook(prepayment_fn=ConstantPrepaymentFunction(1 - 0.8**12)),
        templates=[],
        excess_mode=ExcessMode.CARRY,
    )
    funding = engine.run().funding_book
    # The January reset rolls only the remaining 70. The February forecast
    # of 14 did not materialize, so an extra 14 is needed until March.
    assert [(t.start_date, t.maturity_date) for t in funding.funding_tickets] == [
        (start, payment),
        (start, reset),
        (reset, february),
        (reset, march),
        (february, march),
    ]
    np.testing.assert_allclose([t.amount[0] for t in funding.funding_tickets], [30, 70, 14, 56, 14])
    assert [(t.start_date, t.maturity_date) for t in funding.lp_tickets] == [
        (start, payment),
        (start, february),
        (start, march),
        (february, march),
    ]
    np.testing.assert_allclose([t.amount[0] for t in funding.lp_tickets], [30, 14, 56, 14])
