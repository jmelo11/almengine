"""Contractual balances and payment dates for existing and new loans."""

from bisect import bisect_right
from dataclasses import KW_ONLY, dataclass
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta

from almengine.conventions import Frequency, RepaymentType
from almengine.instrument.rollovertemplate import RolloverTemplate
from almengine.timegrid import TimeGrid


@dataclass
class PaymentStream:
    """Principal on contractual dates, starting with the balance at issue or snapshot.

    The last axis of outstanding follows schedule. Earlier axes, when present,
    hold market scenarios. A projected loan keeps the fraction surviving
    prepayment at each reporting close, starting with one on its issue date.
    """

    identifier: str
    schedule: list[date]
    outstanding: np.ndarray
    _: KW_ONLY
    reset_dates: tuple[date, ...] = ()
    survival: np.ndarray | None = None

    @property
    def redemption(self) -> np.ndarray:
        """Contractual principal due on each date after the initial balance."""
        return -np.diff(self.outstanding, axis=-1)

    @classmethod
    def pool(
        cls, streams: list["PaymentStream"], as_of: date, reset_dates: list[date]
    ) -> "PaymentStream":
        """Combine repayments sharing a fixing calendar, keeping every settlement date."""
        payments = {}
        for stream in streams:
            first = bisect_right(stream.schedule, as_of)
            for due, amount in zip(
                stream.schedule[first:], stream.redemption[first - 1 :], strict=True
            ):
                payments[due] = payments.get(due, 0.0) + amount
        dates = sorted(payments)
        balances = np.zeros(len(dates) + 1)
        remaining = 0.0
        for i in reversed(range(len(dates))):
            remaining += payments[dates[i]]
            balances[i] = remaining
        identifier = streams[0].identifier if len(streams) == 1 else f"Pool of {len(streams)} loans"
        return cls(identifier, [as_of, *dates], balances, reset_dates=tuple(reset_dates))

    def _scheduled_balances(self, grid: "TimeGrid") -> np.ndarray:
        """Balance after each settlement at spot and each subsequent close."""
        indices = [bisect_right(self.schedule, day) - 1 for day in grid.observations]
        balances = self.outstanding[..., indices]
        if self.schedule[0] > grid.start_date:
            balances[..., : grid.observations[self.schedule[0]]] = 0
        return balances

    def balances_on(self, grid: "TimeGrid") -> np.ndarray:
        """Actual principal from the snapshot through the final close."""
        balances = self._scheduled_balances(grid)
        if self.survival is not None:
            balances = balances * self.survival
        return balances

    def redemptions_on(self, grid: "TimeGrid") -> np.ndarray:
        """Principal settled in each reporting period, excluding issuance and prepayment."""
        amounts = -np.diff(self._scheduled_balances(grid), axis=-1)
        if self.schedule[0] > grid.start_date:
            amounts[..., : grid.observations[self.schedule[0]]] = 0
        if self.survival is not None:
            amounts = amounts * self.survival[:, :-1]
        return amounts

    def prepayments_on(self, grid: "TimeGrid") -> np.ndarray:
        """Apply the change in survival to principal left after scheduled payments."""
        balances = self._scheduled_balances(grid)
        if self.survival is None:
            return np.zeros_like(balances[..., 1:])
        return balances[..., 1:] * -np.diff(self.survival, axis=1)

    def remaining(self, as_of: date, observation: int):
        """Yield unpaid principal by date using only prepayments realized by as_of."""
        if as_of < self.schedule[0] or as_of >= self.schedule[-1]:
            return
        survival = self.survival[:, observation] if self.survival is not None else 1.0
        first = bisect_right(self.schedule, as_of)
        payments = self.redemption
        for i in range(first, len(self.schedule)):
            yield self.schedule[i], payments[..., i - 1] * survival

    @staticmethod
    def payment_dates(start: date, maturity: date, frequency: Frequency) -> list[date]:
        """Include origination, regular payment dates and any short final period."""
        if maturity <= start:
            raise ValueError("Maturity must be after origination.")
        dates = [start]
        while True:
            due = start + relativedelta(months=len(dates) * frequency.value)
            if due >= maturity:
                return dates + [maturity]
            dates.append(due)

    @staticmethod
    def payment_schedule(grid: "TimeGrid", step: int, template: "RolloverTemplate"):
        """Payment months and dates for a new loan, including payments beyond the forecast."""
        maturity = template.periods_until_maturity * grid.frequency.value
        interval = template.payment_frequency.value
        months = list(range(interval, maturity, interval)) + [maturity]
        # Contract dates stay on the grid's original day of month after a short February.
        offset = (step + 1) * grid.frequency.value
        dates = [grid.start_date + relativedelta(months=offset + m) for m in months]
        return np.array(months), dates

    @staticmethod
    def reset_schedule(grid: "TimeGrid", step: int, template: "RolloverTemplate"):
        """Return the months since issue and dates of subsequent coupon resets."""
        months = grid.frequency.value
        fixed = template.fixed_rate_periods * months
        maturity = template.periods_until_maturity * months
        if fixed == maturity:
            return [], []

        interval = template.rate_index.tenor
        first = fixed or interval
        offset = (step + 1) * months
        resets = list(range(first, maturity, interval))
        dates = [grid.start_date + relativedelta(months=offset + m) for m in resets]
        return resets, dates

    @staticmethod
    def french_balances(amount, rate, year_fractions):
        """Set equal principal-plus-interest payments at issue and return the principal balances."""
        rates = np.atleast_1d(rate)
        growth = 1 + rates[:, None] * year_fractions
        if np.any(growth <= 0):
            raise ValueError("Each payment period needs a positive accrual factor.")

        discounts = 1 / np.cumprod(growth, axis=1)
        payment = amount / discounts.sum(axis=1)
        balances = np.zeros((len(rates), len(year_fractions) + 1))
        balances[:, 0] = amount
        # The last payment clears the remaining balance.
        for period in range(1, len(year_fractions)):
            interest = balances[:, period - 1] * rates * year_fractions[period - 1]
            principal = payment - interest
            balances[:, period] = balances[:, period - 1] - principal
        return balances[0] if np.ndim(rate) == 0 else balances

    @staticmethod
    def bullet_balances(amount, year_fractions):
        """All principal stays outstanding until the last payment date."""
        balances = np.full(len(year_fractions) + 1, amount, dtype=float)
        balances[-1] = 0.0
        return balances

    @classmethod
    def balances(cls, repayment_type, amount, rate, year_fractions):
        """Choose the principal schedule for a single loan or a vector of issue coupons."""
        if repayment_type == RepaymentType.FRENCH:
            return cls.french_balances(amount, rate, year_fractions)
        balances = cls.bullet_balances(amount, year_fractions)
        if np.ndim(rate) == 0:
            return balances
        return np.broadcast_to(balances, (len(rate), len(balances)))

    @staticmethod
    def monthly_balances(payment_months, balances):
        """Carry the outstanding between payments and include the balance at maturity."""
        months = np.arange(payment_months[-1] + 1)
        payments_made = np.searchsorted(payment_months, months, side="right")
        return balances[:, payments_made]

    def plot(self, ax, kind="outstanding"):
        """Draw principal outstanding or redemptions on the supplied Matplotlib axes."""
        if kind == "outstanding":
            ax.step(self.schedule, self.outstanding, where="post", label=self.identifier)
        elif kind == "redemption":
            ax.plot(self.schedule[1:], self.redemption, label=self.identifier)
        ax.tick_params(axis="x", rotation=45)
