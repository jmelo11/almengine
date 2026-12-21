"""Fund the principal and liquidity requirements of one loan book."""

from bisect import bisect_left, bisect_right
from dataclasses import dataclass, field
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta

from almengine.instrument.loanbook import LoanBook
from almengine.instrument.paymentstream import PaymentStream
from almengine.models.market.marketstate import MarketState
from almengine.models.prepayment import PrepaymentFunction


@dataclass(frozen=True)
class FundingTicket:
    """A fixed-rate borrowing (positive) or investment (negative) repaid at maturity.

    Supply a signed amount and annual decimal rate for each opening ticket.
    A trade made during simulation has a start date and one amount and rate per scenario.
    """

    amount: float | np.ndarray
    maturity_date: date
    rate: float | np.ndarray
    start_date: date | None = None

    def __post_init__(self):
        if not np.isfinite(self.amount).all() or not np.isfinite(self.rate).all():
            raise ValueError("Funding amounts and rates must be finite.")


@dataclass
class FundingBook:
    """Benchmark and liquidity tickets for one loan book.

    Each cube holds signed principal by scenario, ticket and observation, starting
    at spot. Interest is the net expense by scenario and reporting period.
    The funding CPR forecasts future repayments from today's actual balance.
    Set store_ticket_cubes to False to keep tickets and costs without expanding
    every ticket into a dense history of balances.
    """

    funding_tickets: list[FundingTicket] = field(default_factory=list)
    funding_cube: np.ndarray | None = None
    funding_interest: np.ndarray | None = None

    lp_tickets: list[FundingTicket] = field(default_factory=list)
    lp_cube: np.ndarray | None = None
    lp_interest: np.ndarray | None = None

    prepayment_fn: PrepaymentFunction | None = None
    store_ticket_cubes: bool = True

    @property
    def n_funding_tickets(self) -> int:
        """Number of benchmark tickets, including investments."""
        return len(self.funding_tickets)

    @property
    def n_lp_tickets(self) -> int:
        """Number of liquidity premium tickets, including investments."""
        return len(self.lp_tickets)

    @staticmethod
    def _opening_balances(tickets, as_of, n_sim):
        """Net the supplied tickets by maturity to measure the initial gap."""
        balances = {}
        for ticket in tickets:
            due = ticket.maturity_date
            if due <= as_of or (ticket.start_date is not None and ticket.start_date > as_of):
                raise ValueError("Opening funding tickets must be live on the snapshot date.")
            if due not in balances:
                balances[due] = np.zeros(n_sim)
            balances[due] += ticket.amount
        return balances

    @staticmethod
    def requirements(streams: list[PaymentStream], as_of: date, observation: int):
        """Match liquidity to repayment and benchmark funding to the earlier reset or repayment."""
        funding = {}
        lp = {}
        for stream in streams:
            reset = bisect_right(stream.reset_dates, as_of)
            next_reset = stream.schedule[-1]
            if reset < len(stream.reset_dates):
                next_reset = stream.reset_dates[reset]
            for due, amount in stream.remaining(as_of, observation):
                benchmark_due = min(due, next_reset)
                funding[benchmark_due] = funding.get(benchmark_due, 0) + amount
                lp[due] = lp.get(due, 0) + amount
        return funding, lp

    def _forecast(self, funding, lp, book, market_state, as_of, forecast_dates):
        """Apply one funding CPR forecast to both legs, preserving exact settlement dates."""

        def by_period(amounts):
            scheduled = np.zeros((market_state.shape[0], len(forecast_dates)))
            for due, amount in amounts.items():
                period = bisect_left(forecast_dates, due)
                scheduled[:, period] += amount
            return scheduled

        # The model sees contractual amounts still due for all loans issued
        # through as_of. Its forecast can extend past the simulation horizon.
        principal = by_period(lp)
        smm = self.prepayment_fn.period_rates(
            book,
            shape=principal.shape,
            market_state=market_state,
            as_of=as_of,
            forecast_dates=forecast_dates,
            redemptions=principal,
        )

        def expected(amounts, scheduled):
            # A reset settles the benchmark leg just like a principal payment.
            # Only earlier prepayments shorten a ticket due on that date.
            # Sum from maturity back to the first forecast period.
            remaining = np.cumsum(np.flip(scheduled, axis=1), axis=1)
            opening = np.flip(remaining, axis=1)
            _, _, prepaid, survival = self.prepayment_fn.apply_schedule(opening, scheduled, smm)
            payments = {}
            for due, amount in amounts.items():
                period = bisect_left(forecast_dates, due)
                payments[due] = amount * survival[:, period]
            for period, due in enumerate(forecast_dates):
                payments[due] = payments.get(due, 0) + prepaid[:, period]
            return payments

        return expected(funding, by_period(funding)), expected(lp, principal)

    @staticmethod
    def _gaps(balances, required, as_of):
        """A positive gap requires borrowing. A negative gap requires an investment."""
        gaps = {}
        for due in sorted(balances.keys() | required.keys()):
            if due <= as_of:
                continue
            balance = balances.get(due, 0)
            amount = required.get(due, 0) - balance
            if not amount.any():
                continue
            # Recomputing survival from a later close can change the last
            # few bits of the same maturity amount. Never round to currency units.
            roundoff = 64 * np.finfo(float).eps * np.abs(balance)
            amount[np.abs(amount) <= roundoff] = 0
            if amount.any():
                gaps[due] = amount
        return gaps

    def _cashflows(self, tickets, grid, n_sim):
        """Include interest earned or paid between observations, even on an intra-period roll."""
        dates = [grid.start_date, *grid.bucket_dates]
        days = np.array([d.toordinal() for d in dates])
        cube = np.zeros((n_sim, len(tickets), len(dates))) if self.store_ticket_cubes else None
        interest = np.zeros((n_sim, grid.n_step))
        for i, ticket in enumerate(tickets):
            start = (ticket.start_date or grid.start_date).toordinal()
            end = ticket.maturity_date.toordinal()
            amount = np.atleast_1d(ticket.amount)[:, None]
            rate = np.atleast_1d(ticket.rate)[:, None]
            if cube is not None:
                cube[:, i] = amount * ((start <= days) & (days < end))
            days_active = np.minimum(days[1:], end) - np.maximum(days[:-1], start)
            interest += amount * rate * np.maximum(days_active, 0) * grid.basis
        return cube, interest

    def rebalance(
        self, source_book: LoanBook, originated_book: LoanBook, market_state: MarketState
    ) -> "FundingBook":
        """Return a funded projection without altering the opening instruments."""
        grid = source_book.time_grid
        result = FundingBook(
            funding_tickets=self.funding_tickets.copy(),
            lp_tickets=self.lp_tickets.copy(),
            prepayment_fn=self.prepayment_fn,
            store_ticket_cubes=self.store_ticket_cubes,
        )
        n_sim = market_state.shape[0]
        funding = self._opening_balances(self.funding_tickets, grid.start_date, n_sim)
        lp = self._opening_balances(self.lp_tickets, grid.start_date, n_sim)

        streams = []
        dates = {grid.start_date, *grid.bucket_dates}
        for book in (source_book, originated_book):
            for cohort in book.cohorts.values():
                streams.extend(cohort.streams)
                for stream in cohort.streams:
                    dates.update(d for d in stream.reset_dates if d <= grid.bucket_dates[-1])

        closes = grid.bucket_dates.copy()
        if self.prepayment_fn is not None and streams:
            last_due = max(stream.schedule[-1] for stream in streams)
            while closes[-1] < last_due:
                months = (len(closes) + 1) * grid.frequency.value
                closes.append(grid.start_date + relativedelta(months=months))

        for as_of in sorted(dates):
            observation = bisect_right(grid.bucket_dates, as_of)
            required_funding, required_lp = self.requirements(streams, as_of, observation)
            if self.prepayment_fn is not None and required_lp:
                last_close = bisect_left(closes, max(required_lp)) + 1
                required_funding, required_lp = self._forecast(
                    required_funding,
                    required_lp,
                    source_book,
                    market_state,
                    as_of,
                    closes[observation:last_close],
                )

            funding_gaps = self._gaps(funding, required_funding, as_of)
            lp_gaps = self._gaps(lp, required_lp, as_of)
            if not funding_gaps and not lp_gaps:
                continue

            curve, spread_curve = market_state.curves_at(as_of)
            for due, amount in funding_gaps.items():
                rate = curve.forward_rate(as_of, due, grid.basis)
                result.funding_tickets.append(FundingTicket(amount, due, rate, as_of))

            for due, amount in lp_gaps.items():
                # The LP rate is the all-in forward less the benchmark forward.
                benchmark = curve.forward_rate(as_of, due, grid.basis)
                spread = spread_curve.forward_rate(as_of, due, grid.basis)
                accrual = (due - as_of).days * grid.basis
                premium = (1 + benchmark * accrual) * spread
                result.lp_tickets.append(FundingTicket(amount, due, premium, as_of))

            # Each maturity is matched exactly after trading the gap.
            funding, lp = required_funding, required_lp

        result.funding_cube, result.funding_interest = self._cashflows(
            result.funding_tickets, grid, n_sim
        )
        result.lp_cube, result.lp_interest = self._cashflows(result.lp_tickets, grid, n_sim)
        return result
