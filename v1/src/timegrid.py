"""Calendar periods for observations and interest accrual."""

from dataclasses import dataclass
from datetime import date
from functools import cached_property

import numpy as np
from dateutil.relativedelta import relativedelta

from almengine.conventions import Frequency


@dataclass(frozen=True)
class TimeGrid:
    """Calendar buckets from the snapshot through the horizon in years.

    The basis is the interest accrual per calendar day. Growth and CPR use
    the length of a regular bucket expressed as a fraction of twelve months.
    """

    start_date: date
    horizon: int  # years
    frequency: Frequency = Frequency.MONTHLY
    basis: float = 1 / 360

    def __post_init__(self):
        if not isinstance(self.horizon, int) or self.horizon < 1:
            raise ValueError("The horizon must be a positive number of whole years.")
        if not np.isfinite(self.basis) or self.basis <= 0:
            raise ValueError("The accrual fraction per calendar day must be positive and finite.")

    @property
    def dt(self) -> float:
        return self.frequency.value / 12

    @property
    def n_step(self) -> int:
        return self.horizon * 12 // self.frequency.value

    @cached_property
    def bucket_dates(self) -> list[date]:
        return [
            self.start_date + relativedelta(months=i * self.frequency.value)
            for i in range(1, self.n_step + 1)
        ]

    @cached_property
    def observations(self) -> dict[date, int]:
        """Map spot and reporting dates to their columns in the market paths."""
        dates = [self.start_date, *self.bucket_dates]
        return {day: column for column, day in enumerate(dates)}

    @cached_property
    def month_days(self) -> np.ndarray:
        """Calendar days in each month, grouped by reporting period."""
        dates = [self.start_date + relativedelta(months=m) for m in range(12 * self.horizon + 1)]
        days = np.diff([d.toordinal() for d in dates])
        return days.reshape(self.n_step, self.frequency.value)

    @property
    def year_fractions(self) -> np.ndarray:
        """Interest accrual fraction for each reporting period."""
        return self.month_days.sum(axis=1) * self.basis
