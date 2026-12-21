from dataclasses import dataclass

import numpy as np

from almengine.instrument.loanbook import LoanBook
from almengine.models.market.marketstate import MarketState
from almengine.models.volume.volumemodel import VolumeModel


@dataclass
class ConstantGrowthVolumeModel(VolumeModel):
    """Grow the initial outstanding using annual decimal growth rates."""

    annual_growth: float | np.ndarray

    def generate(self, book: LoanBook, market_state: MarketState) -> np.ndarray:
        """Compound growth over each time step, starting with the opening balance."""
        rates = np.asarray(self.annual_growth)
        if rates.ndim == 0:
            rates = np.full(market_state.shape, rates.item())
        if rates.shape != market_state.shape:
            raise ValueError(f"Expected annual growth shape {market_state.shape}.")
        if (
            np.ma.is_masked(self.annual_growth)
            or not np.isfinite(rates).all()
            or (rates < -1).any()
        ):
            raise ValueError("Growth rates must be finite and at least -100%.")
        opening = book.outstanding[:, 0].sum()
        growth = (1 + rates) ** book.time_grid.dt
        return opening * np.cumprod(growth, axis=1)
