"""Model settings, template terms and independently loaded example positions."""

import csv
import json
from datetime import date
from pathlib import Path

import pytest

from almengine import (
    FundingBook,
    FundingTicket,
    Loan,
    LoanAggregator,
    SimulationConfigReader,
    TemplateConfigReader,
)


@pytest.fixture
def examples():
    return Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def config(examples):
    inputs = SimulationConfigReader.read(examples / "models.yml")
    inputs.n_sim = 3
    return inputs


@pytest.fixture
def templates(examples):
    return TemplateConfigReader.read(examples / "templates.yml")


@pytest.fixture
def loans(examples):
    return [Loan.from_dict(record) for record in json.loads((examples / "loans.json").read_text())]


@pytest.fixture
def book(config, loans):
    return LoanAggregator(config.time_grid).aggregate(loans, name="Synthetic EUR loans")


@pytest.fixture
def funding_book(examples):
    legs = {"funding_tickets": [], "lp_tickets": []}
    with (examples / "funding.csv").open(newline="") as file:
        for row in csv.DictReader(file):
            legs[row["leg"]].append(
                FundingTicket(
                    float(row["amount"]),
                    date.fromisoformat(row["maturity_date"]),
                    float(row["rate"]),
                )
            )
    return FundingBook(**legs)
