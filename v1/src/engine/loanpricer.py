"""Par pricing of each new issue on its actual payment dates."""

import numpy as np

from almengine.conventions import RepaymentType
from almengine.instrument.paymentstream import PaymentStream
from almengine.instrument.rollovertemplate import RolloverTemplate
from almengine.models.market.marketstate import MarketState


class LoanPricer:
    """Price a template at one issue date, with one result per market scenario."""

    def __init__(self, market_state: MarketState, template: RolloverTemplate, step: int):
        self.market_state = market_state
        self.template = template
        self.grid = market_state.time_grid
        self.observation = step + 1
        self.issue_date = self.grid.bucket_dates[step]
        self.payment_months, self.payment_dates = PaymentStream.payment_schedule(
            self.grid, step, template
        )
        months = self.grid.frequency.value
        self.fixed_months = template.fixed_rate_periods * months
        self.reset_months, self.reset_dates = PaymentStream.reset_schedule(
            self.grid, step, template
        )

        days = [(d - self.issue_date).days for d in self.payment_dates]
        self.accruals = np.diff(days, prepend=0) * self.grid.basis

        self.curve, spread_curve = market_state.curves_at(self.observation)
        self.discounts = self.curve.discount_factor(self.payment_dates)
        # With continuous compounding, adding zero spreads multiplies discount factors.
        self.funding_discounts = self.discounts * spread_curve.discount_factor(self.payment_dates)

    @staticmethod
    def par_rate(opening, accruals, discounts, end_discount):
        """Coupon that prices one unit at par for the supplied principal schedule.

        Principal left after the earlier repayments is worth par at the end of
        the fixed term. The final fixed interest can be due after that date.
        """
        repayments = opening[:, :-1] - opening[:, 1:]
        principal_pv = (repayments * discounts[:, :-1]).sum(axis=1)
        principal_pv += opening[:, -1] * end_discount
        annuity = (opening * accruals * discounts).sum(axis=1)
        return (1 - principal_pv) / annuity

    def fixed_benchmark(self) -> np.ndarray:
        """Solve for the spread-free coupon up to maturity or the first floating reset."""
        if self.template.fixed_rate_periods == 0:
            raise ValueError("A floating loan uses its index fixing at issue.")
        reset_date = self.reset_dates[0] if self.reset_dates else self.payment_dates[-1]
        count = np.searchsorted(self.payment_months, self.fixed_months) + 1
        discounts = self.discounts[:, :count]
        end_discount = self.curve.discount_factor(reset_date)
        accruals = self.accruals[:count].copy()
        accruals[-1] -= (self.payment_dates[count - 1] - reset_date).days * self.grid.basis

        if self.template.repayment_type == RepaymentType.BULLET:
            return (1 - end_discount) / (discounts * accruals).sum(axis=1)

        # For a French loan the coupon also determines how quickly principal falls.
        # The par rate lies between the smallest and largest period forward rates.
        ends = discounts.copy()
        ends[:, -1] = end_discount
        forwards = -np.diff(ends, axis=1, prepend=1.0) / (discounts * accruals)
        lower = forwards.min(axis=1)
        upper = forwards.max(axis=1)
        # Halve the interval until it reaches the precision of a double.
        for _ in range(52):
            coupon = (lower + upper) / 2
            balances = PaymentStream.french_balances(1.0, coupon, self.accruals)
            par = self.par_rate(balances[:, :count], accruals, discounts, end_discount)
            lower = np.where(coupon < par, coupon, lower)
            upper = np.where(coupon < par, upper, coupon)
        return (lower + upper) / 2

    def benchmark_rates(self, n_months: int) -> np.ndarray:
        """Apply each fixing from its reset month until the next reset."""
        benchmark = np.empty((self.market_state.shape[0], n_months))
        index = self.template.rate_index
        if self.fixed_months:
            benchmark[:, : self.fixed_months] = self.fixed_benchmark()[:, None]
        else:
            fixing = self.market_state.fixing(index, self.issue_date)
            benchmark[:, : index.tenor] = fixing[:, None]

        for month, reset_date in zip(self.reset_months, self.reset_dates, strict=True):
            if month >= n_months:
                break
            fixing = self.market_state.fixing(index, reset_date)
            benchmark[:, month : month + index.tenor] = fixing[:, None]
        return benchmark

    def price(self, n_months: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return monthly benchmarks, the issue premium and the full principal profile per unit lent."""
        benchmark = self.benchmark_rates(n_months)
        premium = np.zeros(len(benchmark))
        # Price the same repayments on both curves. A French loan's initial coupon
        # includes the premium, so update the repayments until the premium is stable.
        for _ in range(30):
            coupon = benchmark[:, 0] + premium + self.template.client_margin
            balances = PaymentStream.balances(
                self.template.repayment_type, 1.0, coupon, self.accruals
            )
            opening = balances[:, :-1]
            funding = self.par_rate(
                opening, self.accruals, self.funding_discounts, self.funding_discounts[:, -1]
            )
            reference = self.par_rate(opening, self.accruals, self.discounts, self.discounts[:, -1])
            implied = funding - reference
            if np.all(np.abs(implied - premium) < 1e-13):
                break
            premium = implied
        else:
            raise ValueError(
                f"Liquidity premium did not converge for {self.template.identifier} on {self.issue_date}."
            )

        monthly = PaymentStream.monthly_balances(self.payment_months, balances)
        return benchmark, implied, monthly
