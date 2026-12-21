from ..timegrid import TimeGrid
from dataclasses import dataclass
import numpy as np
from ..models.market.marketpaths import MarketPaths
from .cohort import Cohort
from .cohortstate import CohortState


@dataclass
class EngineResults:
    # Pricipal arrays
    exisint_pricipal: np.ndarray  # [S, T]
    new_principal: np.ndarray  # [S, T]

    existing_funding_pricipal: np.ndarray  # [S, T]
    new_funding_pricipal: np.ndarray  # [S, T]

    # Rates
    existing_client_rate: np.ndarray  # [S, T]
    new_client_rate: np.ndarray  # [S, T]
    existing_funding_rate: np.ndarray  # [S, T]
    new_funding_rate: np.ndarray  # [S, T]
    existing_lp_rate: np.ndarray  # [S, T]
    new_lp_rate: np.ndarray  # [S, T]


class ForecastEngine:
    def __init__(self, volume: np.ndarray, cohorts: list[Cohort], time_grid: TimeGrid,
                 market_paths: MarketPaths, n_batches: int = 16, n_blocks: int = 2048):
        self.n_batches = n_batches
        self.n_blocks = n_blocks
        self.volume = volume
        self.time_grid = time_grid
        self.market_paths = market_paths
        self.cohort = self.cohort

    def forecast(self):
        tt = self.time_grid.bucket_dates
        states = [CohortState.from_cohort(c) for c in self.cohort]
        for i, t in enumerate(tt):
            vol_next = self.volume[i]
            vol_last = np.array([s.outstanding[:, i]] for s in states).sum()
            amort = np.array([s.redemptions[:, i] for s in states]).sum()
            origination = np.maximum(vol_next - (vol_last - amort), 0)
            new_trades = self._create_templated_trades(
                origination, self.market_paths, tt)  # where do we add them?
            self._add_new_trades(new_trades, states)    
            states = [CohortState(t=t+1,) for s in states]

    def _originate(self):
        pass

    def _create_templated_trades(self):
        pass

    def _add_new_trades(self):
        pass
