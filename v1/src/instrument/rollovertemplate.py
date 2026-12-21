"""Contract terms for newly originated loans."""

from dataclasses import dataclass

import numpy as np

from almengine.conventions import Frequency, RateIndex, RepaymentType
from almengine.models.prepayment import PrepaymentFunction


@dataclass(frozen=True)
class RolloverTemplate:
    """Terms of new loans in grid steps, with an optional CPR model for this template."""

    identifier: str
    repayment_type: RepaymentType
    rate_index: RateIndex
    fixed_rate_periods: int
    periods_until_maturity: int
    client_margin: float
    payment_frequency: Frequency = Frequency.MONTHLY
    share_of_origination: float = 1.0
    prepayment_fn: PrepaymentFunction | None = None

    def __post_init__(self):
        if (
            self.periods_until_maturity <= 0
            or not 0 <= self.fixed_rate_periods <= self.periods_until_maturity
        ):
            raise ValueError(f"Invalid fixed term or maturity for {self.identifier}.")
        if (
            self.fixed_rate_periods < self.periods_until_maturity
            and self.rate_index == RateIndex.NONE
        ):
            raise ValueError(f"{self.identifier} requires a floating index.")
        if not np.isfinite(self.client_margin) or not 0 <= self.share_of_origination <= 1:
            raise ValueError(f"{self.identifier} needs a finite margin and a share in [0, 1].")
