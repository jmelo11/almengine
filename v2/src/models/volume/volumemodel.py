"""Generate planned closing balances from growth assumptions or explicit amounts."""

from abc import ABC, abstractmethod
import numpy as np
from almengine.instrument.loanbook import LoanBook
from almengine.models.market.marketstate import MarketState


class VolumeModel(ABC):
    """Generate target closing outstanding by scenario and time step."""

    @abstractmethod
    def generate(self, book: LoanBook, market_state: MarketState) -> np.ndarray:
        """Return closing targets in the currency of the book."""
