"""Stochastic target closing balances."""

from dataclasses import dataclass

import numpy as np

from almengine.instrument.loanbook import LoanBook
from almengine.models.market.marketstate import MarketState
from almengine.models.volume.volumemodel import VolumeModel


@dataclass(frozen=True)
class LognormalVolumeModel(VolumeModel):
    """Grow principal at an expected annual effective rate with annual log volatility."""

    annual_growth: float
    volatility: float
    seed: int | None = None

    def generate(self, book: LoanBook, market_state: MarketState) -> np.ndarray:
        """Generate independent volume paths from the opening principal."""
        if (
            not np.isfinite([self.annual_growth, self.volatility]).all()
            or self.annual_growth <= -1
            or self.volatility < 0
        ):
            raise ValueError("Use finite growth above -100% and nonnegative volatility.")
        opening = book.outstanding[:, 0].sum()
        dt = book.time_grid.dt
        drift = (np.log1p(self.annual_growth) - 0.5 * self.volatility**2) * dt
        shocks = np.random.default_rng(self.seed).standard_normal(market_state.shape)
        changes = drift + self.volatility * np.sqrt(dt) * shocks
        return opening * np.exp(np.cumsum(changes, axis=1))
