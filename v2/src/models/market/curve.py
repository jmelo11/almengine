"""Zero rates, discount factors and simple forward rates."""

from datetime import date

import numpy as np


class Curve:
    """Zero rates on one observation date, with one row per scenario.

    Quotes are annual decimals, continuously compounded on ACT/365F.
    Between quoted dates the logarithm of the discount factor is linear in days.
    """

    def __init__(self, as_of: date, dates: list[date], zero_rates: np.ndarray):
        self.as_of = as_of
        self.dates = dates
        self.zero_rates = np.atleast_2d(zero_rates)
        self.days = np.array([0] + [(d - as_of).days for d in dates])
        if not dates or np.any(np.diff(self.days) <= 0):
            raise ValueError("Curve dates must increase from the observation date.")
        if self.zero_rates.shape[1] != len(dates) or not np.isfinite(self.zero_rates).all():
            raise ValueError("Supply one finite zero rate per curve date and scenario.")

        log_discounts = -self.zero_rates * self.days[1:] / 365
        self.log_discounts = np.column_stack([np.zeros(len(self.zero_rates)), log_discounts])

    def discount_factor(self, maturity: date | list[date]) -> np.ndarray:
        """Return one discount factor per scenario and requested date, without extrapolation."""
        single_date = isinstance(maturity, date)
        dates = [maturity] if single_date else maturity
        days = np.array([(d - self.as_of).days for d in dates])
        if np.any(days < 0) or np.any(days > self.days[-1]):
            raise ValueError(f"Curve covers {self.as_of} through {self.dates[-1]}.")

        right = np.searchsorted(self.days, days).clip(min=1)
        left = right - 1
        weight = (days - self.days[left]) / (self.days[right] - self.days[left])
        start = self.log_discounts[:, left]
        end = self.log_discounts[:, right]
        discounts = np.exp(start + weight * (end - start))
        return discounts[:, 0] if single_date else discounts

    def forward_rate(self, start: date, end: date, basis: float = 1 / 360) -> np.ndarray:
        """Simple annual forward between two dates. The default accrual basis is ACT/360."""
        if end <= start:
            raise ValueError("The forward end date must follow its start date.")
        accrual = (end - start).days * basis
        discounts = self.discount_factor([start, end])
        return (discounts[:, 0] / discounts[:, 1] - 1) / accrual
