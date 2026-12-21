"""Rate simulation interface shared by alternative market models."""

from collections.abc import Iterable
from datetime import date
from typing import Protocol

from almengine.models.market.marketstate import MarketState
from almengine.timegrid import TimeGrid


class RateModel(Protocol):
    """Interface for generating rates at spot and each subsequent observation."""

    def simulate(
        self,
        time_grid: TimeGrid,
        n_sim: int,
        *,
        seed: int | None = None,
        fixing_dates: Iterable[date] = (),
    ) -> MarketState:
        """Generate benchmark fixings and curves at reporting dates and any intervening resets."""
        ...
