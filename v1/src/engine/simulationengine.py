"""Coordinate balance targets, new lending and funding."""

import numpy as np

from almengine.engine.loanpricer import LoanPricer
from almengine.engine.loanprojection import LoanProjection
from almengine.engine.simulationconfig import SimulationConfig
from almengine.engine.simulationtemplate import (
    ExcessMode,
    SimulationResult,
    SimulationTemplate,
)
from almengine.instrument.fundingbook import FundingBook
from almengine.instrument.loanbook import LoanBook
from almengine.instrument.paymentstream import PaymentStream
from almengine.instrument.rollovertemplate import RolloverTemplate


class SimulationEngine:
    """Coordinate the source loans, closing targets and new lending in each scenario."""

    def __init__(self, template: SimulationTemplate, *, excess_mode: ExcessMode):
        self.template = template
        self.excess_mode = excess_mode
        self.grid = template.source_book.time_grid
        self.market_state = template.market_state
        self.projection = LoanProjection(self.market_state)

    @classmethod
    def from_config(
        cls,
        config: SimulationConfig,
        *,
        source_book: LoanBook,
        funding_book: FundingBook,
        templates: list[RolloverTemplate],
        excess_mode: ExcessMode,
    ) -> "SimulationEngine":
        """Generate the market and volume paths for the supplied books and rollover terms."""
        grid = config.time_grid
        fixing_dates = set()
        for cohort in source_book.cohorts.values():
            fixing_dates.update(reset for _, reset in cohort.reset_weights)

        # New lending is decided after the paths are drawn. Include the possible
        # resets of each issue when its tenor falls between reporting dates.
        for terms in templates:
            if terms.rate_index.tenor % grid.frequency.value == 0:
                continue
            for step in range(grid.n_step - 1):
                _, dates = PaymentStream.reset_schedule(grid, step, terms)
                fixing_dates.update(d for d in dates if d < grid.bucket_dates[-1])

        fixing_dates.difference_update(grid.bucket_dates)
        options = {"fixing_dates": sorted(fixing_dates)} if fixing_dates else {}
        market_state = config.market_model.simulate(grid, config.n_sim, seed=config.seed, **options)
        template = SimulationTemplate(
            source_book=source_book,
            funding_book=funding_book,
            templates=templates,
            market_state=market_state,
            volume_evolution=config.volume.generate(source_book, market_state),
            prepayment_fn=config.prepayment_fn,
        )
        return cls(template, excess_mode=excess_mode)

    def run(self) -> SimulationResult:
        """Project the loans, fill closing shortfalls and fund the resulting balances."""
        book = self.template.source_book
        model = self.template.prepayment_fn
        if model is None:
            smm = np.zeros(self.market_state.shape)
        else:
            smm = model.period_rates(
                book, shape=self.market_state.shape, market_state=self.market_state
            )

        source_book = self.projection.project_source(book, smm)
        originated_book, excess_balance = self.originate(source_book.closing.sum(axis=1), smm)
        funding_book = self.template.funding_book.rebalance(
            source_book, originated_book, self.market_state
        )
        return SimulationResult(source_book, originated_book, excess_balance, funding_book)

    def originate(self, source_closing: np.ndarray, smm: np.ndarray) -> tuple[LoanBook, np.ndarray]:
        """Allocate lending at the close of each step. New issues start running off next step."""
        templates = self.template.templates
        n_step = self.grid.n_step
        originated_book = self.projection.new_lending(templates)
        excess_balance = np.zeros_like(source_closing)
        closing = source_closing.copy()

        # An explicit template model replaces the book rate for that template only.
        template_rates = []
        for template in templates:
            if template.prepayment_fn is None:
                template_rates.append(smm)
            else:
                rates = template.prepayment_fn.period_rates(
                    self.template.source_book,
                    shape=self.market_state.shape,
                    market_state=self.market_state,
                )
                template_rates.append(rates)

        for step in range(n_step):
            surviving = closing[:, step]
            target = self.template.volume_evolution[:, step]
            gap = target - surviving
            # Ignore roundoff from combining cohorts and issue dates.
            gap[np.isclose(target, surviving, rtol=64 * np.finfo(float).eps, atol=1e-14)] = 0

            if self.excess_mode == ExcessMode.RAISE and (gap < 0).any():
                scenario = np.flatnonzero(gap < 0)[0]
                raise ValueError(
                    f"Scenario {scenario} on {self.grid.bucket_dates[step]} exceeds "
                    f"its closing target by {-gap[scenario]:,.2f}."
                )
            excess_balance[:, step] = np.maximum(-gap, 0)
            if not (gap > 0).any():
                continue
            if not templates:
                raise ValueError("A positive origination requires a rollover template.")

            lending = np.maximum(gap, 0)
            for template, rates in zip(templates, template_rates, strict=True):
                amount = lending * template.share_of_origination
                pricer = LoanPricer(self.market_state, template, step)
                cohort = originated_book.cohorts[template.identifier]
                stream = self.projection.add_issue(cohort, amount, pricer, rates)
                closing += stream.balances_on(self.grid)[:, 1:]

        self.projection.finalize_lending(originated_book)
        return originated_book, excess_balance

    def template_implied_cashflows(self, issue_step: int = 0) -> np.ndarray:
        """Monthly principal due for one unit lent per scenario and template, through maturity."""
        if not 0 <= issue_step < self.grid.n_step:
            raise ValueError(f"Issue step {issue_step} is outside the grid.")
        templates = self.template.templates
        max_periods = max((template.periods_until_maturity for template in templates), default=0)
        months = max_periods * self.grid.frequency.value
        redemptions = np.zeros((self.market_state.shape[0], len(templates), months))
        for i, template in enumerate(templates):
            pricer = LoanPricer(self.market_state, template, issue_step)
            _, _, balances = pricer.price(1)
            principal = balances[:, :-1] - balances[:, 1:]
            redemptions[:, i, : principal.shape[1]] = principal
        return redemptions
