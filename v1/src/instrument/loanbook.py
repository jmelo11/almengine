"""Contractual and simulated loan books grouped by loan terms."""

from dataclasses import dataclass
from datetime import date

import numpy as np

from almengine.conventions import RateIndex
from almengine.instrument.loan import CohortKey
from almengine.instrument.paymentstream import PaymentStream
from almengine.timegrid import TimeGrid


@dataclass
class Cohort:
    """Loans sharing terms, with a stream per reset calendar or issue date.

    Rates are annual decimals weighted by principal-days in each reporting period.
    Client and benchmark rates in a snapshot cover only known days. The margin
    and liquidity premium are contractual across the whole period. Reset weights
    give the share of the period accruing at each future fixing.
    """

    key: CohortKey | str
    loan_ids: tuple[str, ...] | None
    rate_index: RateIndex
    streams: list[PaymentStream]
    principal_days: np.ndarray
    client_rate: np.ndarray
    benchmark_rate: np.ndarray
    client_margin: np.ndarray
    liquidity_premium: np.ndarray
    known_rate_fraction: np.ndarray
    reset_weights: dict[tuple[int, date], float]

    @property
    def n_loans(self) -> int | None:
        """Number of identified loans, when individual contracts are available."""
        return len(self.loan_ids) if self.loan_ids is not None else None


@dataclass
class LoanBook:
    """Read dated payments from each cohort or request amounts on the reporting grid.

    Reported amounts have axes (cohort, period) with a leading scenario axis
    for projections. Each report is derived from the streams when requested.
    """

    name: str
    time_grid: TimeGrid
    cohorts: dict[CohortKey | str, Cohort]
    n_sim: int | None = None

    @property
    def cohort_keys(self) -> tuple[CohortKey | str, ...]:
        """Loan groups or template identifiers in reporting order."""
        return tuple(self.cohorts)

    @property
    def n_loans(self) -> int | None:
        """Individual loan count, or None for lending specified as amounts."""
        if any(cohort.loan_ids is None for cohort in self.cohorts.values()):
            return None
        return sum(cohort.n_loans for cohort in self.cohorts.values())

    @property
    def shape(self) -> tuple[int, ...]:
        """Dimensions of a reported amount."""
        shape = (len(self.cohorts), self.time_grid.n_step)
        return shape if self.n_sim is None else (self.n_sim, *shape)

    def _balances(self) -> np.ndarray:
        """Aggregate the snapshot and each close once per requested balance report."""
        balances = np.zeros((*self.shape[:-1], self.time_grid.n_step + 1))
        for i, cohort in enumerate(self.cohorts.values()):
            for stream in cohort.streams:
                balances[..., i, :] += stream.balances_on(self.time_grid)
        return balances

    @property
    def outstanding(self) -> np.ndarray:
        """Opening principal in each reporting period."""
        return self._balances()[..., :-1]

    @property
    def closing(self) -> np.ndarray:
        """Principal after repayments, prepayments and new lending at each close."""
        return self._balances()[..., 1:]

    @property
    def redemptions(self) -> np.ndarray:
        """Scheduled principal after prepayments through the preceding close."""
        amounts = np.zeros(self.shape)
        for i, cohort in enumerate(self.cohorts.values()):
            for stream in cohort.streams:
                amounts[..., i, :] += stream.redemptions_on(self.time_grid)
        return amounts

    @property
    def amortization_factor(self) -> np.ndarray:
        """Share of opening principal due in each period, zero after repayment."""
        opening = self.outstanding
        return np.divide(self.redemptions, opening, out=np.zeros_like(opening), where=opening > 0)

    @property
    def prepayments(self) -> np.ndarray | None:
        """Principal prepaid during each period, available for projections."""
        if self.n_sim is None:
            return None
        amounts = np.zeros(self.shape)
        for i, cohort in enumerate(self.cohorts.values()):
            for stream in cohort.streams:
                amounts[:, i] += stream.prepayments_on(self.time_grid)
        return amounts

    @property
    def originations(self) -> np.ndarray | None:
        """Principal issued at each close, excluding loans held at the snapshot."""
        if self.n_sim is None:
            return None
        amounts = np.zeros(self.shape)
        for i, cohort in enumerate(self.cohorts.values()):
            for stream in cohort.streams:
                issue = self.time_grid.observations[stream.schedule[0]]
                if issue:
                    amounts[:, i, issue - 1] += stream.outstanding[..., 0]
        return amounts

    @property
    def accrued_interest(self) -> np.ndarray | None:
        """Interest accrued in each period using the book's day-count basis."""
        if self.n_sim is None:
            return None
        interest = np.zeros(self.shape)
        for i, cohort in enumerate(self.cohorts.values()):
            interest[:, i] = cohort.client_rate * cohort.principal_days * self.time_grid.basis
        return interest
