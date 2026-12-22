# gridmixer

Hourly dispatch model of Belgium and its neighbours (France, the Netherlands, Germany-Luxembourg and Great Britain) in [PyPSA](https://pypsa.org), built from public data: one node per bidding zone, linked by the cross-border connections. Any year from 2018 (before it, there is no gas price).

## Installation

Python 3.11 to 3.14. From the repository root, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

With pip instead: `pip install -e . pytest`.

## API keys

Two sources need a key:

- **ENTSO-E** (`download_entsoe_generation.py`, `download_entsoe_neighbours.py`, `download_be_scheduled_exchanges.py`): create an account on the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu) and ask for access to its API, as described in [ENTSO-E's help article](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188). Save the token in `entsoe_tokens.json` in the repository root (ignored by git):

  ```json
  {"api_key": "your token"}
  ```

- **Energy Map** (`download_carbon_and_energymap.py --energymap`, EEX gas hub spot prices): create an account on [Energy Map](https://energy-map.info) and pass its API key in the environment variable `ENERGYMAP_TOKEN`. The API allows 10 calls per month; the script makes one call per run and at most one per day.

The other sources need no key: Elia Open Data, JAO, Elexon and NESO (Great Britain), World Bank, ECB, EEX, Trading Hub Europe, NaTran, ONS, Gasradar, the UK ETS Authority, DESNZ, NISRA, euets.info and powerplantmatching.

## Usage

Run everything from the repository root: downloads go to `data/`, results to `results/`. For 2023:

```bash
python scripts/download_entsoe_generation.py 2023
python scripts/download_entsoe_neighbours.py FR 2023
python scripts/download_entsoe_neighbours.py NL 2023
python scripts/download_entsoe_neighbours.py DE_LU 2023
python scripts/download_gb.py 2023
python scripts/download_fuel_carbon.py
python scripts/download_gas_prices.py 2023
ENERGYMAP_TOKEN=<your key> python scripts/download_carbon_and_energymap.py --energymap

python scripts/build_pypsa_inputs.py 2023
python -m experiments.phase3_run_pypsa 2023
python -m experiments.phase3_validate_pypsa 2023
```

`download_carbon_and_energymap.py` reads PDF reports with `pdftotext` (package `poppler-utils`), and comes after the two scripts above it because it uses their files. The Internet Archive no longer serves the EEX file with the Belgian gas price of 8 December 2022 to 23 January 2023: the script rebuilds it, with 42 days from the EEX index and 5 days (8 to 12 December 2022) from the Dutch price plus the interpolated price difference.

A year that is not complete stops at the last full day that every source has, with a warning. Downloads that already exist are skipped: delete the files of that year to fetch newer data.

**Missing data.** Days and hours that a source does not cover take a substitute (for example the Dutch gas price where the Belgian one is missing, or the last known coal price). Each substitute is a warning, printed by the build and the run, and saved in `data/pypsa_inputs/<year>/data_notes.csv` and next to the results. Show these warnings with the results.

**A new year.** `price_signals/be_units.csv` lists the Belgian power plants, with their yearly energy and CO2 emissions for finished years (2017 to 2025). The current year runs without an update: its plants and capacities come from the ENTSO-E files, and its emission rates from the latest measured year. Once a year is over and its files are downloaded again, `python scripts/build_be_units_years.py --download` adds it. The EU publishes the emissions of a year in the following April: run the script again then.

The run options `--anchor`, `--maxbex` and `--np-box` also need `scripts/download_elia.py 2023`, `scripts/download_be_scheduled_exchanges.py 2023 2023`, `scripts/download_jao_maxbex.py 2023` and `scripts/download_jao_minmax_np.py 2023`; the JAO data exist from 2022. `python -m experiments.phase3_run_pypsa --help` lists all options.

Tests: `uv run pytest`.
