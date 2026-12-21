from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike
from almengine.instrument.loanbook import LoanBook
from almengine.models.market.marketstate import MarketState
from almengine.models.volume.volumemodel import VolumeModel


@dataclass
class PlannedVolumeModel(VolumeModel):
    """Closing balances in book currency, shared by all scenarios or supplied per scenario."""

    targets: ArrayLike

    def generate(self, book: LoanBook, market_state: MarketState) -> np.ndarray:
        """Expand a common plan over scenarios. The first entry is the first closing balance."""
        targets = np.asarray(self.targets, dtype=float)
        if targets.ndim == 1 and len(targets) == market_state.shape[1]:
            return np.broadcast_to(targets, market_state.shape)
        if targets.shape != market_state.shape:
            raise ValueError(
                f"Expected {market_state.shape[1]} closing targets or a matrix of shape {market_state.shape}."
            )
        return targets
