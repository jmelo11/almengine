"""Scenario rate paths and curves at each market observation."""

from dataclasses import dataclass, field
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta

from almengine.conventions import RateIndex
from almengine.models.market.curve import Curve
from almengine.timegrid import TimeGrid


@dataclass
class MarketState:
    """Annual rates by scenario and date. Column zero holds today's spot rates.

    Floating rates are keyed by index. Zero rates and liquidity premiums use
    tenors in months. The simulation shape excludes the spot column.
    Intervening reset dates have a vector per index in fixings and a pair
    of benchmark and liquidity curves in fixing_curves. They add no columns
    to the reporting paths.
    """

    time_grid: TimeGrid
    benchmark_rates: dict[RateIndex, np.ndarray]
    zero_rates: dict[int, np.ndarray]
    liquidity_premium_rates: dict[int, np.ndarray]
    fixings: dict[date, dict[RateIndex, np.ndarray]] = field(default_factory=dict)
    fixing_curves: dict[date, tuple[Curve, Curve]] = field(default_factory=dict)
    shape: tuple[int, int] = field(init=False)

    def __post_init__(self):
        curves = (self.benchmark_rates, self.zero_rates, self.liquidity_premium_rates)
        paths = [path for curve in curves for path in curve.values()]
        if not paths or paths[0].ndim != 2 or not len(paths[0]):
            raise ValueError("Provide at least one rate scenario.")

        n_sim = len(paths[0])
        self.shape = (n_sim, self.time_grid.n_step)
        for path in paths:
            if path.shape != (n_sim, self.time_grid.n_step + 1):
                raise ValueError("Each rate path needs spot and one column per time step.")
            if np.ma.is_masked(path) or not np.isfinite(path).all():
                raise ValueError("Market rates must be present and finite.")
            if not np.all(path[:, 0] == path[0, 0]):
                raise ValueError("Scenarios must share the same spot quote.")

        for day, quotes in self.fixings.items():
            for index, values in quotes.items():
                if (
                    values.shape != (n_sim,)
                    or np.ma.is_masked(values)
                    or not np.isfinite(values).all()
                ):
                    raise ValueError(f"Expected one finite {index} fixing per scenario on {day}.")

    def fixing(self, index: RateIndex, fixing_date: date) -> np.ndarray:
        """Return the index fixing for each scenario on the exact contractual date."""
        observation = self.time_grid.observations.get(fixing_date)
        try:
            if observation is not None:
                return self.benchmark_rates[index][:, observation]
            return self.fixings[fixing_date][index]
        except KeyError as error:
            raise ValueError(f"Missing {index} fixing on {fixing_date}.") from error

    def curves_at(self, observation: int | date) -> tuple[Curve, Curve]:
        """Get both curves by reporting column (zero is spot) or exact market date."""
        if isinstance(observation, date):
            if observation not in self.time_grid.observations:
                try:
                    return self.fixing_curves[observation]
                except KeyError as error:
                    raise ValueError(f"Missing funding curves on {observation}.") from error
            observation = self.time_grid.observations[observation]
        if not 0 <= observation <= self.time_grid.n_step:
            raise ValueError(f"Observation {observation} is outside the market grid.")
        offset = observation * self.time_grid.frequency.value
        start = self.time_grid.start_date
        as_of = start + relativedelta(months=offset)

        def curve(quotes):
            tenors = sorted(quotes)
            if not tenors:
                raise ValueError(
                    "Provide benchmark and liquidity curves for new lending and funding trades."
                )
            dates = [start + relativedelta(months=offset + m) for m in tenors]
            rates = np.column_stack([quotes[m][:, observation] for m in tenors])
            return Curve(as_of, dates, rates)

        return curve(self.zero_rates), curve(self.liquidity_premium_rates)
