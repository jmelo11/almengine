"""Apply scenario fixings and prepayments and accumulate new lending."""

from dataclasses import replace

import numpy as np

from almengine.engine.loanpricer import LoanPricer
from almengine.instrument.loanbook import Cohort, LoanBook
from almengine.instrument.paymentstream import PaymentStream
from almengine.instrument.rollovertemplate import RolloverTemplate
from almengine.models.market.marketstate import MarketState
from almengine.models.prepayment import PrepaymentFunction


class LoanProjection:
    """Project coupons and principal on the same payment streams used for funding."""

    def __init__(self, market_state: MarketState):
        self.market_state = market_state
        self.time_grid = market_state.time_grid

    def project_source(self, book: LoanBook, smm: np.ndarray) -> LoanBook:
        """Share contractual balances and apply the book's prepayment path to each stream."""
        survival = PrepaymentFunction.survival(smm)
        cohorts = {}
        for key, cohort in book.cohorts.items():
            benchmark = np.broadcast_to(
                cohort.benchmark_rate * cohort.known_rate_fraction, smm.shape
            ).copy()
            for (step, reset_date), weight in cohort.reset_weights.items():
                fixing = self.market_state.fixing(cohort.rate_index, reset_date)
                benchmark[:, step] += fixing * weight

            days = cohort.principal_days * survival[:, :-1]
            active = days > 0
            cohorts[key] = replace(
                cohort,
                streams=[replace(stream, survival=survival) for stream in cohort.streams],
                principal_days=days,
                benchmark_rate=np.where(active, benchmark, 0),
                client_rate=np.where(
                    active, benchmark + cohort.client_margin + cohort.liquidity_premium, 0
                ),
                client_margin=np.where(active, cohort.client_margin, 0),
                liquidity_premium=np.where(active, cohort.liquidity_premium, 0),
                known_rate_fraction=np.where(active, cohort.known_rate_fraction, 0),
            )
        return LoanBook(book.name, self.time_grid, cohorts, len(smm))

    def new_lending(self, templates: list[RolloverTemplate]) -> LoanBook:
        """Accumulate the accruals of successive issues under their template identifier."""
        shape = self.market_state.shape
        cohorts = {}
        for template in templates:
            cohorts[template.identifier] = Cohort(
                key=template.identifier,
                loan_ids=None,
                rate_index=template.rate_index,
                streams=[],
                principal_days=np.zeros(shape),
                benchmark_rate=np.zeros(shape),
                client_margin=np.full(shape, template.client_margin),
                liquidity_premium=np.zeros(shape),
                known_rate_fraction=np.zeros(shape),
                reset_weights={},
                client_rate=np.zeros(shape),
            )
        return LoanBook("New lending", self.time_grid, cohorts, shape[0])

    def add_issue(
        self, cohort: Cohort, amount: np.ndarray, pricer: LoanPricer, smm: np.ndarray
    ) -> PaymentStream:
        """Price one issue, retain its contractual dates and accumulate its coupon accruals."""
        months = self.time_grid.frequency.value
        issue = pricer.observation
        periods = min(pricer.template.periods_until_maturity, self.time_grid.n_step - issue)
        n_months = periods * months
        benchmark, premium, balances = pricer.price(max(n_months, 1))
        survival = PrepaymentFunction.survival(smm, issue)
        payment_months = np.insert(pricer.payment_months, 0, 0)
        stream = PaymentStream(
            pricer.template.identifier,
            [pricer.issue_date, *pricer.payment_dates],
            balances[:, payment_months] * amount[:, None],
            reset_dates=tuple(pricer.reset_dates),
            survival=survival,
        )
        cohort.streams.append(stream)
        if periods == 0:
            return stream

        # Weight by the balance in each month, even within a quarterly or annual report.
        future = slice(issue, issue + periods)
        monthly = balances[:, :n_months].reshape(len(amount), periods, months)
        surviving_amount = amount[:, None] * survival[:, future]
        weights = monthly * self.time_grid.month_days[future] * surviving_amount[:, :, None]
        principal_days = weights.sum(axis=2)
        cohort.principal_days[:, future] += principal_days
        cohort.benchmark_rate[:, future] += (weights * benchmark.reshape(monthly.shape)).sum(axis=2)
        cohort.liquidity_premium[:, future] += principal_days * premium[:, None]
        return stream

    def finalize_lending(self, book: LoanBook) -> None:
        """Convert each template's accrued totals into annual rates."""
        for cohort in book.cohorts.values():
            active = cohort.principal_days > 0
            for values in (cohort.benchmark_rate, cohort.liquidity_premium):
                np.divide(values, cohort.principal_days, out=values, where=active)
            cohort.client_margin[~active] = 0
            cohort.client_rate = (
                cohort.benchmark_rate + cohort.client_margin + cohort.liquidity_premium
            )
            cohort.known_rate_fraction = active.astype(float)
