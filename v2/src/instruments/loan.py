"""Loan contracts and the features that define cohorts."""

from dataclasses import dataclass
from datetime import date
import numpy as np

from ..conventions import Frequency, RateIndex, RateType, RepaymentType, Source


@dataclass(frozen=True)
class ResetDetails:
    """
        Information about when the loan resets the rate. This will be used
        to aggregate them.
    """
    rate_index: RateIndex
    next_reset_in: int
    reset_every: int
    reset_lag: int


@dataclass
class PaymentStream:
    """
    Principal and redemptions over time for a given loan or aggregation of loans.
    """
    schedule: list[date]
    outstanding: np.ndarray
    redemptions: np.ndarray
    reset_dates: tuple[date, ...] = ()


@dataclass
class RateConditions:
    """
        Details related to the loan's rate conditions.
    """
    rate_type: RateType

    client_rate: float
    client_spread: float
    benchmark_rate: float | None = None
    liquidity_premium: float | None = None

    next_fixing_date: date | None = None
    last_fixing_date: date | None = None

    # is set after construction
    reset_details: ResetDetails | None = None


@dataclass
class Loan:
    """An individual loan and its contractual payment stream."""
    loan_id: str
    start_date: date
    maturity_date: date
    principal: float
    repayment_type: RepaymentType
    payment_frequency: Frequency
    rate_conditions: RateConditions

    book_id: str | None = None
    payment_stream: PaymentStream | None = None
    source: Source = Source.EXISTING
