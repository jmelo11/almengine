"""Read the scenario grid and the economic models selected for a simulation."""

from collections.abc import Callable
from datetime import date
from pathlib import Path
from typing import ClassVar

from almengine.conventions import Frequency, RateIndex
from almengine.engine.simulationconfig import SimulationConfig
from almengine.io.configfile import read_config
from almengine.models.market.hw import HullWhiteModel
from almengine.models.market.ratemodel import RateModel
from almengine.models.prepayment import ConstantPrepaymentFunction, PrepaymentFunction
from almengine.models.volume.constantgrowthvolume import ConstantGrowthVolumeModel
from almengine.models.volume.lognormalvolume import LognormalVolumeModel
from almengine.models.volume.plannedgrowth import PlannedVolumeModel
from almengine.models.volume.volumemodel import VolumeModel
from almengine.timegrid import TimeGrid


def model(section: str, choices: list[str], data: dict):
    parameters = dict(data[section])
    name = parameters.pop("model", None)
    if name not in choices:
        raise ValueError(
            f"Unknown {section} model {name!r}. Choose from {', '.join(choices)}."
        )
    return choices[name](**parameters)


class SimulationConfigReader:
    """Select model constructors by name. Subclasses can supply additional choices."""

    @staticmethod
    def _hull_white(
        *, reference_index, zero_rates, liquidity_premium_rates, basis_spreads=None, **parameters
    ):
        """Convert curve tenors and index names for the Hull–White constructor."""

        def monthly_quotes(quotes):
            # JSON object keys are strings. YAML may have parsed the months as numbers.
            result = {}
            for tenor, rate in quotes.items():
                month = int(tenor) if isinstance(tenor, str) else tenor
                if month in result:
                    raise ValueError(f"Duplicate curve tenor {month}M.")
                result[month] = rate
            return result

        return HullWhiteModel(
            reference_index=RateIndex(reference_index),
            basis_spreads={
                RateIndex(index): spread for index, spread in (basis_spreads or {}).items()
            },
            zero_rates=monthly_quotes(zero_rates),
            liquidity_premium_rates=monthly_quotes(liquidity_premium_rates),
            **parameters,
        )

    rate_models: ClassVar[dict[str, Callable[..., RateModel]]] = {
        "hull_white": _hull_white}

    volume_models: ClassVar[dict[str, Callable[..., VolumeModel]]] = {
        "constant_growth": ConstantGrowthVolumeModel,
        "planned_growth": ConstantGrowthVolumeModel,
        "planned_vector": PlannedVolumeModel,
        "lognormal_growth": LognormalVolumeModel,
    }

    prepayment_models: ClassVar[dict[str, Callable[..., PrepaymentFunction]]] = {
        "constant": ConstantPrepaymentFunction
    }

    @classmethod
    def read(cls, path: str | Path) -> SimulationConfig:
        """Decode YAML or JSON assumptions and identify invalid inputs by filename."""
        data = read_config(path)
        try:
            return cls.from_dict(data)
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid model configuration in {Path(path).name}: {error}"
            ) from error

    @classmethod
    def from_dict(cls, data: dict) -> SimulationConfig:
        """Build the selected models without generating paths or opening any trade files."""

        extra = data.keys() - {"time_grid", "n_sim",
                               "seed", "rates", "volume", "prepayment"}
        if extra:
            raise ValueError(
                f"Unexpected model configuration fields: {', '.join(sorted(extra))}.")
        grid = dict(data["time_grid"])
        if isinstance(grid["start_date"], str):
            grid["start_date"] = date.fromisoformat(grid["start_date"])
        grid["frequency"] = Frequency(grid.get("frequency", 1))
        return SimulationConfig(
            time_grid=TimeGrid(**grid),
            n_sim=data["n_sim"],
            seed=data.get("seed"),
            market_model=model("rates", cls.rate_models, data),
            volume=model("volume", cls.volume_models, data),
            prepayment_fn=model("prepayment", cls.prepayment_models, data)
            if "prepayment" in data
            else None,
        )
