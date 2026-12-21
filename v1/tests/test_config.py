"""Read economic assumptions and independent templates, then supply the opening books."""

import json
from datetime import date
from typing import ClassVar

import numpy as np
import pytest
import yaml

from almengine import (
    ExcessMode,
    FundingBook,
    LoanAggregator,
    MarketState,
    PlannedVolumeModel,
    RateIndex,
    SimulationConfigReader,
    SimulationEngine,
    TemplateConfigReader,
)


def test_independent_formats_and_funding(examples, book, funding_book):
    engines = []
    for model_format, template_format in (("yml", "json"), ("json", "yml")):
        config = SimulationConfigReader.read(examples / f"models.{model_format}")
        templates = TemplateConfigReader.read(examples / f"templates.{template_format}")
        engines.append(
            SimulationEngine.from_config(
                config,
                source_book=book,
                funding_book=funding_book,
                templates=templates,
                excess_mode=ExcessMode.CARRY,
            )
        )

    left, right = [engine.run() for engine in engines]
    for first, second in (
        (left.source_book, right.source_book),
        (left.originated_book, right.originated_book),
    ):
        np.testing.assert_array_equal(first.outstanding, second.outstanding)
        np.testing.assert_array_equal(first.redemptions, second.redemptions)
        np.testing.assert_array_equal(first.prepayments, second.prepayments)
        np.testing.assert_array_equal(first.originations, second.originations)
        np.testing.assert_array_equal(first.accrued_interest, second.accrued_interest)
        for key, cohort in first.cohorts.items():
            other = second.cohorts[key]
            np.testing.assert_array_equal(cohort.benchmark_rate, other.benchmark_rate)
            np.testing.assert_array_equal(cohort.client_rate, other.client_rate)
            np.testing.assert_array_equal(cohort.client_margin, other.client_margin)
            np.testing.assert_array_equal(cohort.liquidity_premium, other.liquidity_premium)
            np.testing.assert_array_equal(cohort.known_rate_fraction, other.known_rate_fraction)
    np.testing.assert_array_equal(
        left.funding_book.funding_interest, right.funding_book.funding_interest
    )
    np.testing.assert_array_equal(left.funding_book.lp_interest, right.funding_book.lp_interest)
    closing = left.source_book.closing.sum(axis=1) + left.originated_book.closing.sum(axis=1)
    expected = engines[0].template.volume_evolution + left.excess_balance
    # Compare sums of signed euro amounts with sub-cent rounding tolerance.
    np.testing.assert_allclose(closing, expected, rtol=0, atol=1e-8)
    for cube in (left.funding_book.funding_cube, left.funding_book.lp_cube):
        np.testing.assert_allclose(cube[:, :, 1:].sum(axis=1), closing, rtol=0, atol=1e-8)


def test_planned_vector_is_closing_principal_in_every_scenario(tmp_path, examples, book, templates):
    data = json.loads((examples / "models.json").read_text())
    data["n_sim"] = 3
    data["time_grid"]["start_date"] = date(2026, 1, 1)
    plan = [450_000 + 1_000 * step for step in range(24)]
    data["volume"] = {"model": "planned_vector", "targets": plan}
    path = tmp_path / "models.yaml"
    path.write_text(yaml.safe_dump(data))
    config = SimulationConfigReader.read(path)
    engine = SimulationEngine.from_config(
        config,
        source_book=book,
        funding_book=FundingBook(),
        templates=templates,
        excess_mode=ExcessMode.RAISE,
    )
    result = engine.run()
    actual = result.source_book.closing.sum(axis=1) + result.originated_book.closing.sum(axis=1)
    np.testing.assert_allclose(actual, [plan] * 3, rtol=0, atol=1e-8)


def test_scenario_specific_targets(config, book):
    market = config.market_model.simulate(config.time_grid, 3, seed=123)
    targets = np.arange(72).reshape(3, 24)
    np.testing.assert_array_equal(PlannedVolumeModel(targets).generate(book, market), targets)
    with pytest.raises(ValueError, match="closing targets"):
        PlannedVolumeModel(np.zeros(23)).generate(book, market)


def test_models_can_be_reused_across_opening_books(config, book, loans):
    config.n_sim = 5
    small = LoanAggregator(config.time_grid).aggregate([loans[1]])
    market = config.market_model.simulate(config.time_grid, config.n_sim, seed=config.seed)
    targets = config.volume.generate(book, market)
    assert targets.shape == (5, 24)
    np.testing.assert_allclose(targets[:, -1], 418222.97, atol=0.005, rtol=0)
    np.testing.assert_allclose(config.volume.generate(small, market)[:, -1], 200_000 * 1.02**2)


def test_lognormal_target_limit_and_repeatability(examples, config, book):
    data = json.loads((examples / "models.json").read_text())
    market = config.market_model.simulate(config.time_grid, 3, seed=config.seed)
    expected = config.volume.generate(book, market)
    data["volume"].update(model="lognormal_growth", volatility=0.0, seed=81)
    flat = SimulationConfigReader.from_dict(data).volume.generate(book, market)
    np.testing.assert_allclose(flat, expected)
    data["volume"]["volatility"] = 0.12
    volume = SimulationConfigReader.from_dict(data).volume
    paths = volume.generate(book, market)
    assert (paths > 0).all() and np.ptp(paths[:, -1]) > 0
    np.testing.assert_array_equal(paths, volume.generate(book, market))


def test_other_rate_model_uses_its_own_inputs(examples, book, templates):
    class FlatRates:
        def __init__(self, rate):
            self.rate = rate

        def simulate(self, time_grid, n_sim, *, seed=None):
            path = np.full((n_sim, time_grid.n_step + 1), self.rate)
            indices = {RateIndex.EURIBOR3m: path, RateIndex.EURIBOR6m: path}
            return MarketState(time_grid, indices, {24: path}, {24: np.zeros_like(path)})

    class Reader(SimulationConfigReader):
        rate_models: ClassVar = {"flat": FlatRates}

    data = json.loads((examples / "models.json").read_text())
    data["rates"] = {"model": "flat", "rate": 0.031}
    engine = SimulationEngine.from_config(
        Reader.from_dict(data),
        source_book=book,
        funding_book=FundingBook(),
        templates=templates,
        excess_mode=ExcessMode.CARRY,
    )
    np.testing.assert_array_equal(engine.market_state.zero_rates[24], 0.031)
    assert engine.run().originated_book.originations.sum() > 0


@pytest.mark.parametrize("section", ["rates", "volume", "prepayment"])
def test_unknown_model_is_rejected(examples, section):
    data = json.loads((examples / "models.json").read_text())
    data[section]["model"] = "unknown"
    with pytest.raises(ValueError, match=f"Unknown {section} model"):
        SimulationConfigReader.from_dict(data)


def test_configuration_boundaries(examples, tmp_path):
    with pytest.raises(ValueError, match="configuration"):
        SimulationConfigReader.read(tmp_path / "input.txt")
    path = tmp_path / "incomplete.yml"
    path.write_text("n_sim: 1")
    with pytest.raises(ValueError, match="incomplete.yml.*time_grid"):
        SimulationConfigReader.read(path)
    path.write_text("!!python/object:builtins.object {}")
    with pytest.raises(yaml.constructor.ConstructorError):
        SimulationConfigReader.read(path)
    data = json.loads((examples / "models.json").read_text())
    for key in ("loans", "funding_book", "templates"):
        with pytest.raises(ValueError, match=key):
            SimulationConfigReader.from_dict({**data, key: []})
    path.write_text("templates: []\nloans: []")
    with pytest.raises(ValueError, match="only the templates"):
        TemplateConfigReader.read(path)


def test_yaml_tenors_are_not_truncated_or_overwritten(examples):
    data = yaml.safe_load((examples / "models.yml").read_text())
    quotes = data["rates"]["zero_rates"]
    quotes[1.5] = 0.02
    with pytest.raises(ValueError, match="whole months"):
        SimulationConfigReader.from_dict(data)
    del quotes[1.5]
    quotes["1"] = 0.03
    with pytest.raises(ValueError, match="Duplicate curve tenor"):
        SimulationConfigReader.from_dict(data)
