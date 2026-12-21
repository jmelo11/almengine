# almengine

Simulate a loan book, new lending and the cost of funding across interest rate scenarios. The examples start with fixed, floating and mixed loans, apply prepayments and issue loans to meet closing targets. The engine rebalances benchmark and liquidity funding independently.

## Install from this directory

Use Python 3.11 or later. From the directory containing `pyproject.toml`, create a virtual environment and install the package in editable mode.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. To run the notebooks and tests, install the optional dependencies in the same environment.

```bash
python -m pip install -e ".[examples,test]"
python -m pytest
python -m jupyter lab examples
```

## Run a simulation

Choose [economic models](examples/models.yml) and [rollover terms](examples/templates.yml) independently. Your application loads the opening loans and funding tickets. The following example reads [sample loans](examples/loans.json) from the project directory and starts with an empty funding book, so the engine raises all initial funding at spot.

```python
import json
from pathlib import Path

from almengine import (
    ConstantPrepaymentFunction, ExcessMode, FundingBook, Loan, LoanAggregator,
    SimulationConfigReader, SimulationEngine, TemplateConfigReader,
)

config = SimulationConfigReader.read("examples/models.yml")
templates = TemplateConfigReader.read("examples/templates.yml")

records = json.loads(Path("examples/loans.json").read_text())
loans = [Loan.from_dict(record) for record in records]
book = LoanAggregator(config.time_grid).aggregate(loans, name="Synthetic EUR loans")

engine = SimulationEngine.from_config(
    config,
    source_book=book,
    funding_book=FundingBook(prepayment_fn=ConstantPrepaymentFunction(0.03)),
    templates=templates,
    excess_mode=ExcessMode.CARRY,
)
result = engine.run()
closing = result.source_book.closing.sum(axis=1) + result.originated_book.closing.sum(axis=1)
print(f"First scenario, final balance: EUR {closing[0, -1]:,.2f}")
```

For existing funding, pass a `FundingBook` with separate lists of benchmark and liquidity tickets. The [full simulation notebook](examples/03_simulation.ipynb) reads [sample tickets](examples/funding.csv) and shows where to use your own import code. The engine takes the resulting books in memory. You can reuse the same model assumptions and templates with a different set of trades.

## Examples

Open each notebook with the environment where you installed the examples. The notebooks load their input files from the `examples` directory.

1. [Contractual book](examples/01_contractual_book.ipynb) groups loans and inspects the known coupon before a reset.
2. [Hull–White scenarios](examples/02_hull_white.ipynb) plots the reference index and checks the fixed spreads.
3. [Lending and funding](examples/03_simulation.ipynb) reconciles closing balances and measures net interest after funding.

## Configuration

Both readers accept `.yml`, `.yaml` and `.json`. Use ISO dates, one currency per book and annual rates in decimals. For example, 12 basis points is `0.0012`.

### Economic models

[models.yml](examples/models.yml) and [models.json](examples/models.json) define the grid, scenario count, random seed, rate process, target volume and optional prepayment model. The grid counts years for the horizon and months for the reporting frequency. The grid limits the number of reporting periods. Principal due later remains outstanding at the last close and retains its contractual maturity for funding.

Select a model explicitly in each section. For example, these three alternatives for `volume` define a deterministic growth path, an explicit plan and a stochastic growth path.

| Model | Input | Closing target |
| --- | --- | --- |
| `planned_growth` | `annual_growth: 0.02` | Opening principal compounded at 2% annually. A scenario-by-period matrix of annual growth rates is also accepted. |
| `planned_vector` | `targets: [410000, 415000, 420000, 425000]` | One amount per period, shared across scenarios. This example covers four periods. Supply a matrix for scenario-specific plans. |
| `lognormal_growth` | `annual_growth: 0.02`, `volatility: 0.08`, `seed: 81` | Stochastic balances with 2% expected annual growth and 8% annual log volatility. Use a separate seed for rates. |

The constant prepayment model takes the annual conditional prepayment rate (CPR) as a decimal in `const_cpr`. It applies after scheduled repayments. New loans first become eligible in the period after issuance. Omit the `prepayment` section for zero book-level prepayments.

To supply a different rate process in Python, assign `config.market_model` an object with `simulate(time_grid, n_sim, *, seed, fixing_dates=())` returning a `MarketState`. The engine supplies `fixing_dates` when a loan can reset between reporting dates. For each of those dates, provide a vector of annual rates per index in `MarketState.fixings[day]` and the benchmark and liquidity curves in `MarketState.fixing_curves[day]`.

Volume models implement `generate(book, market_state)`. For file-based selection, subclass `SimulationConfigReader` and extend its `rate_models` or `volume_models` dictionary with a name and a constructor accepting the model's parameters. The readers only create the models. `SimulationEngine.from_config` generates the paths.

### Rollover templates

[templates.yml](examples/templates.yml) and [templates.json](examples/templates.json) specify loan terms and shares of new lending. Shares sum to one. Fixed terms and maturities count reporting steps. Payment frequency is in months. For a template-specific prepayment assumption, supply a `prepayment_fn` on the Python `RolloverTemplate`.

### Opening books and excess balances

For a seasoned loan, provide the actual `PaymentStream` when the original principal schedule differs from the one estimated using today's coupon. Funding tickets use a signed amount, a maturity date and a rate. Choose `ExcessMode.CARRY` at runtime to retain surviving principal above target or `ExcessMode.RAISE` to stop at the first infeasible target.

### Interest rates

The one-factor Hull–White model uses exact Gaussian transitions under the risk-neutral measure. Mean reversion is per year and volatility is the absolute annual rate volatility. The example parameters are illustrative. See [John Hull's technical note on the model](https://www-2.rotman.utoronto.ca/~hull/technicalnotes/TechnicalNote31.pdf) for the term structure formulas.

Zero rates and liquidity spreads use continuous compounding on ACT/365F. The initial benchmark curve must cover the forecast **plus** the longest remaining tenor needed for lending, reference fixings and funding. The example uses a 48-month curve for a 24-month forecast and up to 24 months of remaining term. The liquidity curve stays fixed by tenor and must cover the maturities traded. Curves interpolate log discount factors without extrapolation.

At each observation the reference fixing is the simple forward rate over the index tenor. For example, `RateIndex.EURIBOR3m` has the identifier `euribor3m` in files, a `tenor` of 3 months and a daily `basis` of `1 / 360` ([Euribor methodology](https://inte.emmi-benchmarks.eu/globalassets/documents/pdf/euribor/d0034a-2019-euribor-hybrid-methodology_2019_02_12.pdf#page=22)). The index basis is independent of the loan accrual basis. Set `fixing_frequency` on an opening loan only when its contractual reset interval differs from the index tenor.

In the example, 6M Euribor equals 3M Euribor plus 12 basis points on every path. These spreads are direct inputs. The model does not calibrate them from swap quotes.

### Funding prepayments

The simulation above uses 5% annual CPR for the loans and a separate 3% forecast for funding. At each close or intervening reset, the funding book starts from actual outstanding, including lending issued by that date. It applies the supplied forecast to principal remaining after each scheduled payment. For example, if 100 opens the month and 25 amortizes, a 20% **monthly** prepayment rate brings another 15 into that month. If the actual closing balance is 75, the next forecast starts from 75.

To supply a different forecast, pass a `PrepaymentFunction` to `FundingBook(prepayment_fn=...)`. Its `cpr` method receives the projected source book and the following keyword arguments.

- `as_of` is the rebalance date. Use market observations in `market_state` only through that date.
- `forecast_dates` contains the remaining reporting dates through the last contractual payment, including any dates beyond the simulation horizon.
- `redemptions` contains the remaining contractual principal by scenario and forecast period for both existing loans and earlier issues. Its row sums give the outstanding balance at the rebalance.
- `shape` is the required shape of the annual CPR array, matching `redemptions`. The forecast can vary by scenario and period.

Both funding legs use that forecast. Without a funding prepayment function, the book funds contractual maturities and adjusts for actual prepayments as they occur.

### Results and timing

Use `book.outstanding` for opening principal, `book.redemptions` for scheduled payments and `book.closing` for the balance after settlement. The ratio `book.amortization_factor` gives the share of opening principal due in the period. Each report has shape `(cohort, period)` in the snapshot and `(scenario, cohort, period)` in a projection. The first reporting period starts at the snapshot.

Each cohort groups loans with the same reset calendar into a `PaymentStream`. New lending has one stream per issue date and template. Each stream retains the contractual balances through maturity, including dates beyond the last report. For example, two payments on January 8 and January 23 appear together in the January report and settle separately for funding.

```python
cohort = book.cohorts[book.cohort_keys[0]]
for stream in cohort.streams:
    for due, amount in zip(stream.schedule[1:], stream.redemption, strict=True):
        print(due, amount)
```

To supply a custom stream, pass the identifier, dates and balances to `PaymentStream`. The first balance is the amount at the start date. Each subsequent balance is the amount left after that payment. The difference between consecutive balances gives the scheduled repayment.

Read annual decimal rates from `cohort.client_rate`, `cohort.benchmark_rate`, `cohort.client_margin` and `cohort.liquidity_premium`. The snapshot reports a zero coupon and zero `cohort.known_rate_fraction` when the fixing is unknown. The margin and premium cover the full accrual period. The engine simulates each contractual reset date on the same path as the reporting dates. The new coupon accrues from the reset date until the next reset, and funding rolls use the curves on that date.

For example, a 3M loan resetting on January 16 uses the January 16 fixing even when the reports close on the first of each month. Read the rate with `market.fixing(RateIndex.EURIBOR3m, reset_date)` and the curves with `market.curves_at(reset_date)`. When running the rate model directly, pass `fixing_dates=[reset_date]` for dates between reports. Missing fixings raise an error. Reporting arrays keep their original shape. With a fixed random seed, use the same set of simulation dates when comparing paths.

Funding cubes have axes `(scenario, ticket, observation)`, including the rebalanced snapshot in column zero. Benchmark funding ends at each repayment or the next reset, whichever happens first. Liquidity funding follows repayments through maturity. Both legs cover the same principal. Add their interest expenses and compare each balance separately with the loan balance. Excess funding creates an offsetting investment at current rates while original tickets retain their rates.

## Measure a large book

After installation, run the [benchmark](benchmarks/loan_book.py) from the project directory on macOS or Linux. It generates 100,000 synthetic loans with up to five years remaining, six rollover templates and 36 monthly periods. It checks closing balances and matches each funding leg to the loans in every scenario. The reported total includes input generation, contractual aggregation, market paths and simulation. The reconciliation runs separately.

```bash
python benchmarks/loan_book.py --scenarios 500 --ticket-cubes
python benchmarks/loan_book.py --scenarios 1000 --payment-days 28
```

The first command aligns payments on one calendar day and retains ticket histories. The second spreads payment and reset dates across the month. More distinct dates can produce many more trades per scenario. Each full balance cube requires eight bytes per scenario, ticket and observation, including spot.

For large runs, use `FundingBook(store_ticket_cubes=False)` to retain signed tickets, rates and interest costs while leaving `funding_cube` and `lp_cube` unset. The benchmark uses this option unless you pass `--ticket-cubes`. The default for the library is to retain both cubes.
