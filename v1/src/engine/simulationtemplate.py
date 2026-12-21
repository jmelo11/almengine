"""Scenario inputs, excess policy and projected books."""

from dataclasses import dataclass, field
from enum import StrEnum

import numpy as np

from almengine.instrument.fundingbook import FundingBook
from almengine.instrument.loanbook import LoanBook
from almengine.instrument.rollovertemplate import RolloverTemplate
from almengine.models.market.marketstate import MarketState
from almengine.models.prepayment import PrepaymentFunction


class ExcessMode(StrEnum):
    """Choose what happens when surviving loans exceed the closing target.

    If 120 opens the period, 5 amortizes and 5 prepays, 110 remains.
    For a target of 100, RAISE stops with an error. CARRY lends zero,
    reports the excess of 10 and opens the next period with 110.
    """

    RAISE = "raise"
    CARRY = "carry"


@dataclass(frozen=True)
class SimulationTemplate:
    """Pair one loan book with its opening funding tickets, targets, market and lending terms."""

    source_book: LoanBook
    volume_evolution: np.ndarray
    market_state: MarketState
    templates: list[RolloverTemplate]
    prepayment_fn: PrepaymentFunction | None = None
    funding_book: FundingBook = field(default_factory=FundingBook)

    def __post_init__(self):
        if self.source_book.n_sim is not None:
            raise ValueError("Start a simulation from the contractual book.")
        if self.source_book.time_grid != self.market_state.time_grid:
            raise ValueError("LoanBook and market grids must agree.")
        if self.volume_evolution.shape != self.market_state.shape:
            raise ValueError(f"Expected target volume shape {self.market_state.shape}.")
        if (
            np.ma.is_masked(self.volume_evolution)
            or not np.isfinite(self.volume_evolution).all()
            or (self.volume_evolution < 0).any()
        ):
            raise ValueError("Closing targets must be finite and nonnegative.")
        shares = [template.share_of_origination for template in self.templates]
        if shares and not np.isclose(sum(shares), 1.0, rtol=0, atol=1e-12):
            raise ValueError("Origination shares must sum to one.")
        if len({template.identifier for template in self.templates}) != len(self.templates):
            raise ValueError("Each rollover template needs a unique identifier.")

        months = self.source_book.time_grid.frequency.value
        for cohort in self.source_book.cohorts.values():
            if cohort.reset_weights and cohort.rate_index not in self.market_state.benchmark_rates:
                raise ValueError(f"Missing {cohort.rate_index} quotes for {cohort.loan_ids}.")
        for template in self.templates:
            maturity = template.periods_until_maturity * months
            fixed = template.fixed_rate_periods * months
            if max(self.market_state.zero_rates, default=0) < maturity:
                raise ValueError(
                    f"The zero curve must cover {template.identifier} through {maturity}M."
                )
            if max(self.market_state.liquidity_premium_rates, default=0) < maturity:
                raise ValueError(
                    f"The liquidity curve must cover {template.identifier} through {maturity}M."
                )
            if fixed < maturity and template.rate_index not in self.market_state.benchmark_rates:
                raise ValueError(f"Missing {template.rate_index} quotes.")


@dataclass(frozen=True)
class SimulationResult:
    """Cashflows for loans held at the snapshot and for subsequent lending.

    funding_book covers surviving source loans and new lending together.
    excess_balance is the positive amount above target by scenario and bucket.
    """

    source_book: LoanBook
    originated_book: LoanBook
    excess_balance: np.ndarray
    funding_book: FundingBook
