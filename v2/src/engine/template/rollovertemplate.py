"""Contract terms for newly originated loans."""

from dataclasses import dataclass

import numpy as np

from ...conventions import Frequency, RateIndex, RepaymentType
from ...models.prepayment import PrepaymentFunction


@dataclass(frozen=True)
class RolloverTemplate:
    """
        A rollover loan template is used to create new originations in the simulation. The 
        parameters defined in the template will be used to create cashflows and compute rates for these new loans.
    """

    identifier: str
    repayment_type: RepaymentType
    rate_index: RateIndex
    fixed_rate_periods: int
    periods_until_maturity: int
    client_margin: float
    payment_frequency: Frequency = Frequency.MONTHLY
    share_of_origination: float = 1.0
    prepayment_fn: PrepaymentFunction | None = None
