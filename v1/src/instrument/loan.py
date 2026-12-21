"""Loan contracts and the features that define cohorts."""

from bisect import bisect_right
from dataclasses import dataclass
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta

from almengine.conventions import Frequency, RateIndex, RateType, RepaymentType, Source
from almengine.instrument.paymentstream import PaymentStream


@dataclass
class RateConditions:
    """Annual decimal rates and the next contractual fixing, with frequency in months."""

    rate_type: RateType
    client_rate: float
    benchmark_rate: float
    rate_index: RateIndex = RateIndex.NONE
    liquidity_premium: float = 0.0
    next_fixing_date: date | None = None
    fixing_frequency: int | None = None  # months, if different from the index tenor
    periods_till_next_fixing: int | None = None  # months if no date is supplied
    last_fixing_date: date | None = None
    fixing_rate: float | None = None

    def __post_init__(self):
        if self.fixing_frequency is None:
            self.fixing_frequency = self.rate_index.tenor


@dataclass(frozen=True)
class CohortKey:
    """Contract features used to group active loans at the snapshot."""

    repayment_type: RepaymentType
    rate_type: RateType
    rate_index: RateIndex
    payment_frequency: Frequency
    months_to_next_payment: int
    months_to_next_fixing: int
    fixing_frequency: int
    source: Source


@dataclass
class Loan:
    """An individual loan and its contractual payment stream."""

    identifier: str
    start_date: date
    maturity_date: date
    amount: float
    repayment_type: RepaymentType
    payment_frequency: Frequency
    rate_conditions: RateConditions
    payment_stream: PaymentStream | None = None
    source: Source = Source.EXISTING

    @staticmethod
    def from_dict(params: dict) -> "Loan":
        """Build a loan from the input fields, accepting dates or ISO date strings."""

        def calendar_date(value):
            return date.fromisoformat(value) if isinstance(value, str) else value

        rates = dict(params["rate_conditions"])
        for key in ("next_fixing_date", "last_fixing_date"):
            if key in rates:
                rates[key] = calendar_date(rates[key])
        rates["rate_type"] = RateType(rates["rate_type"])
        rates["rate_index"] = RateIndex(rates.get("rate_index") or RateIndex.NONE)
        premium = rates.pop("liquidity_premiun", 0.0)
        rates["liquidity_premium"] = rates.get("liquidity_premium", premium) or 0.0
        return Loan(
            identifier=params["id"],
            start_date=calendar_date(params["start"]),
            maturity_date=calendar_date(params["maturity_date"]),
            amount=params["amount"],
            repayment_type=RepaymentType(params["loan_type"]),
            payment_frequency=Frequency(params["payment_frequency"]),
            rate_conditions=RateConditions(**rates),
            source=Source(params.get("source", Source.EXISTING)),
        )

    def build_stream(self):
        """Set the nominal-period principal schedule from the loan terms and return the loan."""
        rates = self.rate_conditions
        if (
            not np.isfinite(
                [self.amount, rates.client_rate, rates.benchmark_rate, rates.liquidity_premium]
            ).all()
            or self.amount <= 0
        ):
            raise ValueError(f"{self.identifier} requires a positive amount and finite rates.")
        schedule = PaymentStream.payment_dates(
            self.start_date, self.maturity_date, self.payment_frequency
        )
        # Existing loan schedules use nominal payment periods.
        year_fractions = np.full(len(schedule) - 1, self.payment_frequency.value / 12)
        balances = PaymentStream.balances(
            self.repayment_type, self.amount, rates.client_rate, year_fractions
        )
        self.payment_stream = PaymentStream(self.identifier, schedule, balances)
        return self

    def next_reset(self, as_of: date) -> date | None:
        """Return the first day with an unknown coupon, or None for a fixed loan."""
        rates = self.rate_conditions
        if rates.rate_type == RateType.FIXED:
            return None

        reset = rates.next_fixing_date
        if reset is None and rates.periods_till_next_fixing is not None:
            reset = as_of + relativedelta(months=rates.periods_till_next_fixing)
        if reset is None or reset <= as_of:
            raise ValueError(f"{self.identifier} needs a future fixing date.")
        return reset

    def key(self, as_of: date) -> CohortKey:
        """Resolve the next payment and fixing relative to the book date."""
        if not self.start_date <= as_of < self.maturity_date:
            raise ValueError(f"{self.identifier} is not active on {as_of}.")
        if self.payment_stream is None:
            self.build_stream()
        dates = self.payment_stream.schedule
        next_payment = dates[bisect_right(dates, as_of)]
        rates = self.rate_conditions
        reset = self.next_reset(as_of)
        if reset is not None and (
            rates.rate_index == RateIndex.NONE or rates.fixing_frequency <= 0
        ):
            raise ValueError(f"{self.identifier} needs an index and positive fixing frequency.")

        def months_until(due: date) -> int:
            months = (due.year - as_of.year) * 12 + due.month - as_of.month
            return months + int(as_of + relativedelta(months=months) < due)

        return CohortKey(
            repayment_type=self.repayment_type,
            rate_type=rates.rate_type,
            rate_index=rates.rate_index if reset is not None else RateIndex.NONE,
            payment_frequency=self.payment_frequency,
            months_to_next_payment=months_until(next_payment),
            months_to_next_fixing=months_until(reset) if reset is not None else 0,
            fixing_frequency=rates.fixing_frequency if reset is not None else 0,
            source=self.source,
        )
