"""Measure opening aggregation and a full seeded simulation of a synthetic loan book."""

import argparse
import resource
import sys
from bisect import bisect_left
from datetime import date
from time import perf_counter

import numpy as np
from dateutil.relativedelta import relativedelta

from almengine import (
    ConstantGrowthVolumeModel,
    ConstantPrepaymentFunction,
    ExcessMode,
    Frequency,
    FundingBook,
    HullWhiteModel,
    Loan,
    LoanAggregator,
    RateConditions,
    RateIndex,
    RateType,
    RepaymentType,
    RolloverTemplate,
    SimulationConfig,
    SimulationEngine,
    TimeGrid,
)


def make_loans(grid, count, payment_days, max_term_months):
    """Vary notional, coupon, age, maturity, reset tenor and calendar day."""
    rng = np.random.default_rng(42)
    ages = rng.integers(1, 25, size=count)
    terms = rng.integers(6, max_term_months + 1, size=count)
    days = rng.integers(1, payment_days + 1, size=count)
    amounts = rng.uniform(50_000, 300_000, size=count)
    coupons = rng.uniform(0.03, 0.06, size=count)
    loans = []
    for i in range(count):
        anchor = grid.start_date.replace(day=int(days[i]))
        start = anchor - relativedelta(months=int(ages[i]))
        maturity = anchor + relativedelta(months=int(terms[i]) - 1)
        rate_type = (RateType.FIXED, RateType.FLOATING, RateType.MIXED)[i % 3]
        index = RateIndex.EURIBOR3m if i % 2 else RateIndex.EURIBOR6m
        reset = anchor + relativedelta(months=index.tenor if rate_type == RateType.FLOATING else 12)
        rates = RateConditions(
            rate_type,
            float(coupons[i]),
            0.025,
            liquidity_premium=0.002,
            rate_index=RateIndex.NONE if rate_type == RateType.FIXED else index,
            next_fixing_date=None if rate_type == RateType.FIXED else reset,
        )
        loans.append(
            Loan(
                str(i),
                start,
                maturity,
                float(amounts[i]),
                RepaymentType.BULLET if i % 5 == 0 else RepaymentType.FRENCH,
                Frequency.QUARTERLY if i % 4 == 0 else Frequency.MONTHLY,
                rates,
            )
        )
    return loans


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--loans", type=int, default=100_000)
    parser.add_argument("--scenarios", type=int, default=500)
    parser.add_argument("--years", type=int, default=3)
    parser.add_argument("--max-term-months", type=int, default=60)
    parser.add_argument("--templates", type=int, choices=range(1, 10), default=6)
    parser.add_argument("--payment-days", type=int, default=1)
    parser.add_argument("--funding-cpr", type=float, default=0.03)
    parser.add_argument(
        "--ticket-cubes",
        action="store_true",
        help="Store each ticket balance at every observation.",
    )
    args = parser.parse_args()
    if not 1 <= args.payment_days <= 28 or args.max_term_months < 6:
        parser.error("Use 1 to 28 payment days and a maximum term of at least 6 months.")
    print(vars(args), flush=True)
    grid = TimeGrid(date(2026, 1, 1), args.years)
    months = 12 * grid.horizon
    max_tenor = max(args.max_term_months, 24)
    model = HullWhiteModel(
        mean_reversion=0.12,
        volatility=0.009,
        zero_rates={3: 0.023, 12: 0.026, months + max_tenor: 0.031},
        liquidity_premium_rates={3: 0.001, max_tenor: 0.0035},
        reference_index=RateIndex.EURIBOR3m,
        basis_spreads={RateIndex.EURIBOR6m: 0.0012},
    )
    config = SimulationConfig(
        grid,
        args.scenarios,
        model,
        ConstantGrowthVolumeModel(0.02),
        ConstantPrepaymentFunction(0.05),
        seed=2026,
    )
    templates = []
    for i in range(args.templates):
        term = 12 + i
        fixed = (term, 0, 6)[i % 3]
        templates.append(
            RolloverTemplate(
                str(i),
                RepaymentType.BULLET if i % 2 else RepaymentType.FRENCH,
                RateIndex.NONE if term == fixed else RateIndex.EURIBOR3m,
                fixed,
                term,
                0.015,
                share_of_origination=1 / args.templates,
            )
        )

    start = perf_counter()
    loans = make_loans(grid, args.loans, args.payment_days, args.max_term_months)
    loaded = perf_counter()
    book = LoanAggregator(grid).aggregate(loans)
    aggregated = perf_counter()
    print(
        f"Inputs {loaded - start:.2f}s, aggregation including payment streams {aggregated - loaded:.2f}s, "
        f"{len(book.cohorts)} cohorts, {sum(len(c.streams) for c in book.cohorts.values())} payment streams",
        flush=True,
    )
    opening_funding = FundingBook(
        prepayment_fn=ConstantPrepaymentFunction(args.funding_cpr),
        store_ticket_cubes=args.ticket_cubes,
    )
    engine = SimulationEngine.from_config(
        config,
        source_book=book,
        funding_book=opening_funding,
        templates=templates,
        excess_mode=ExcessMode.CARRY,
    )
    ready = perf_counter()
    result = engine.run()
    done = perf_counter()
    funding = result.funding_book
    closing = result.source_book.closing.sum(axis=1) + result.originated_book.closing.sum(axis=1)
    np.testing.assert_allclose(
        closing, engine.template.volume_evolution + result.excess_balance, rtol=0, atol=0.01
    )
    opening = book.outstanding[:, 0].sum()
    dates = [grid.start_date, *grid.bucket_dates]
    for tickets in (funding.funding_tickets, funding.lp_tickets):
        # Reconstruct the funded principal directly from signed cash movements.
        movements = np.zeros((args.scenarios, len(dates) + 1))
        for ticket in tickets:
            start_index = bisect_left(dates, ticket.start_date or grid.start_date)
            end_index = bisect_left(dates, ticket.maturity_date)
            movements[:, start_index] += ticket.amount
            movements[:, end_index] -= ticket.amount
        totals = np.cumsum(movements[:, :-1], axis=1)
        np.testing.assert_allclose(totals[:, 0], opening, rtol=0, atol=0.01)
        np.testing.assert_allclose(totals[:, 1:], closing, rtol=0, atol=0.01)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    mib = rss / (1024**2 if sys.platform == "darwin" else 1024)
    dense_mib = (
        (funding.n_funding_tickets + funding.n_lp_tickets)
        * args.scenarios
        * len(dates)
        * 8
        / 1024**2
    )
    print(f"Dense ticket cubes would occupy {dense_mib:.1f} MiB")
    print(
        f"Paths {ready - aggregated:.2f}s, simulation {done - ready:.2f}s, total {done - start:.2f}s, "
        f"peak RSS {mib:.1f} MiB, tickets {funding.n_funding_tickets} + {funding.n_lp_tickets}"
    )


if __name__ == "__main__":
    main()
