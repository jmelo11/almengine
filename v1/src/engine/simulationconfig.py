"""Model choices and scenario settings shared across books."""

from dataclasses import dataclass

from almengine.models.market.ratemodel import RateModel
from almengine.models.prepayment import PrepaymentFunction
from almengine.models.volume.volumemodel import VolumeModel
from almengine.timegrid import TimeGrid


@dataclass
class SimulationConfig:
    """Reusable economic assumptions, independent of the trades and rollover terms."""

    time_grid: TimeGrid
    n_sim: int
    market_model: RateModel
    volume: VolumeModel
    prepayment_fn: PrepaymentFunction | None = None
    seed: int | None = None
