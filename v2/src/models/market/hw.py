"""One-factor Hull–White rate paths fitted to the initial benchmark zero curve."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import date

import numpy as np
from dateutil.relativedelta import relativedelta

from ...conventions import RateIndex
from ...models.market.curve import Curve
from .marketpaths import MarketPaths
from ...timegrid import TimeGrid


@dataclass(frozen=True)
class HullWhiteModel:
    """Constant-parameter, risk-neutral Hull–White model.

    Zero and liquidity quotes are continuously compounded annual decimals keyed
    by tenor in months. Mean reversion is per year and volatility is absolute
    rate volatility per square root of a year. Each basis spread is an annual
    decimal added to the same reference index. Liquidity spreads stay fixed.
    """

    mean_reversion: float
    volatility: float
    zero_rates: dict[int, float]
    liquidity_premium_rates: dict[int, float]
    reference_index: RateIndex
    basis_spreads: dict[RateIndex, float]

    def __post_init__(self):
        if (
            not np.isfinite([self.mean_reversion, self.volatility]).all()
            or min(self.mean_reversion, self.volatility) < 0
        ):
            raise ValueError(
                "Mean reversion and volatility must be finite and nonnegative.")
        if self.reference_index == RateIndex.NONE or RateIndex.NONE in self.basis_spreads:
            raise ValueError(
                "Specify a floating reference index and floating basis indices.")
        if self.reference_index in self.basis_spreads:
            raise ValueError(
                "Specify basis spreads only for indices other than the reference.")
        for quotes in (self.zero_rates, self.liquidity_premium_rates):
            if not quotes or any(not isinstance(m, int) or m < 1 for m in quotes):
                raise ValueError(
                    "Supply benchmark and liquidity tenors in positive whole months.")

    @staticmethod
    def _loading(speed, years):
        """Integral of exp(-speed * u) from zero to years, including the zero-speed limit."""
        if speed == 0:
            return years
        return -np.expm1(-speed * years) / speed

    def simulate(
        self,
        time_grid: TimeGrid,
        n_sim: int,
        *,
        seed: int | None = None,
        fixing_dates: Iterable[date] = (),
    ) -> MarketPaths:
        """Generate spot and subsequent rate observations using exact Gaussian transitions.

        The last initial zero quote must extend beyond the forecast by at least
        the longest required tenor. The same Gaussian factor drives reporting
        dates and contractual fixings. Additional dates leave the reporting
        array shapes unchanged.
        """
        if not isinstance(n_sim, int) or n_sim <= 0:
            raise ValueError("n_sim must be a positive integer.")
        reference_months = self.reference_index.tenor
        forecast_months = time_grid.horizon * 12
        last_tenor = max(self.zero_rates) - forecast_months
        if last_tenor < reference_months:
            raise ValueError(
                f"Extend the initial zero curve through at least {forecast_months + reference_months}M "
                "to generate the reference index at the final close."
            )

        start = time_grid.start_date
        dates = [start + relativedelta(months=m)
                 for m in range(max(self.zero_rates) + 1)]
        calendar_month = {day: m for m, day in enumerate(dates)}
        tenors = sorted(self.zero_rates)
        initial = Curve(
            start, [dates[m] for m in tenors], np.array(
                [self.zero_rates[m] for m in tenors])
        )
        observations = time_grid.observations
        events = sorted(set(fixing_dates).union(observations))
        if events[0] < start or events[-1] > time_grid.bucket_dates[-1]:
            raise ValueError(
                "Fixing dates must fall within the simulation horizon.")

        rng = np.random.default_rng(seed)
        speed = self.mean_reversion
        sigma = self.volatility
        factor = np.zeros(n_sim)
        shape = (n_sim, len(observations))
        zeros = np.empty((*shape, last_tenor))
        spreads = {self.reference_index: 0.0, **self.basis_spreads}
        benchmarks = {index: np.empty(shape) for index in spreads}
        fixings = {}
        fixing_curves = {}
        lp_tenors = sorted(self.liquidity_premium_rates)
        lp_rates = np.broadcast_to(
            [self.liquidity_premium_rates[m]
                for m in lp_tenors], (n_sim, len(lp_tenors))
        )

        previous_time = 0.0
        for as_of in events:
            t = (as_of - start).days / 365
            dt = t - previous_time
            if dt:
                std = sigma * np.sqrt(self._loading(2 * speed, dt))
                factor = np.exp(-speed * dt) * factor + std * \
                    rng.standard_normal(n_sim)
            previous_time = t

            month = calendar_month.get(as_of)
            if month is None:
                maturities = [
                    as_of + relativedelta(months=m) for m in range(1, last_tenor + 1)]
            else:
                # Preserve the grid's original month-end anchor after a short February.
                maturities = dates[month + 1: month + last_tenor + 1]

            # Price all maturities from the same state and today's initial curve.
            discounts = initial.discount_factor([as_of, *maturities])[0]
            term = np.array([(d - start).days / 365 for d in maturities]) - t
            loading = self._loading(speed, term)
            shift = 0.5 * (sigma * self._loading(speed, t)) ** 2
            variance = sigma**2 * self._loading(2 * speed, t)
            log_forward_discount = np.log(discounts[1:] / discounts[0])
            log_discount = (
                log_forward_discount
                - (factor[:, None] + shift) * loading
                - 0.5 * variance * loading**2
            )
            curve = Curve(as_of, maturities, -log_discount / term)
            reference = curve.forward_rate(
                as_of, maturities[reference_months -
                                  1], self.reference_index.basis
            )
            observation = observations.get(as_of)
            quotes = {index: reference + spread for index,
                      spread in spreads.items()}
            if observation is not None:
                zeros[:, observation] = curve.zero_rates
                for index, rates in quotes.items():
                    benchmarks[index][:, observation] = rates
                continue

            fixings[as_of] = quotes
            if month is None:
                lp_dates = [as_of + relativedelta(months=m) for m in lp_tenors]
            else:
                lp_dates = [
                    start + relativedelta(months=month + m) for m in lp_tenors]
            fixing_curves[as_of] = curve, Curve(as_of, lp_dates, lp_rates)

        zero_rates = {m: zeros[:, :, m - 1] for m in range(1, last_tenor + 1)}
        liquidity = {m: np.full(shape, rate)
                     for m, rate in self.liquidity_premium_rates.items()}
        return MarketPaths(time_grid, benchmarks, zero_rates, liquidity, fixings, fixing_curves)
