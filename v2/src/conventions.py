"""Loan and rate conventions shared by contracts and models."""

from dataclasses import dataclass
from enum import Enum, StrEnum


class RepaymentType(StrEnum):
    """Contractual principal repayment method."""

    FRENCH = "french"
    BULLET = "bullet"


class InstrumentType(StrEnum):
    """Instrument families in the balance sheet."""

    TERMDEPOSIT = "term_deposit"
    LOAN = "loan"
    SIGHTDEPOSIT = "sight_deposit"


class RateType(StrEnum):
    """Coupon behaviour before and after the first fixing."""

    FIXED = "fixed"
    FLOATING = "floating"
    MIXED = "mixed"


@dataclass(frozen=True, slots=True)
class _RateIndex:
    """Index identifier, tenor in months and accrual fraction per calendar day."""

    name: str
    tenor: int
    basis: float | None


class RateIndex(StrEnum):
    """Benchmark conventions accessible directly on each enum member.

    The string value remains the identifier used in files and market paths.
    NONE marks contracts without a benchmark.
    """

    def __new__(cls, index: _RateIndex):
        member = str.__new__(cls, index.name)
        member._value_ = index.name
        member._index = index
        return member

    NONE = _RateIndex("none", 0, None)
    EURIBOR1m = _RateIndex("euribor1m", 1, 1 / 360)
    EURIBOR3m = _RateIndex("euribor3m", 3, 1 / 360)
    EURIBOR6m = _RateIndex("euribor6m", 6, 1 / 360)
    EURIBOR12m = _RateIndex("euribor12m", 12, 1 / 360)

    @property
    def tenor(self) -> int:
        """Length of the quoted deposit in months."""
        return self._index.tenor

    @property
    def basis(self) -> float | None:
        """Fraction of a year accrued per calendar day, absent for NONE."""
        return self._index.basis


class Frequency(Enum):
    """Number of months per payment or reporting period."""

    MONTHLY = 1
    QUARTERLY = 3
    SEMIANNUAL = 6
    YEARLY = 12


class Source(StrEnum):
    """Origin of the loans in a cohort."""

    EXISTING = "existing"
    NEW = "new"
