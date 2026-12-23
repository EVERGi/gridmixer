# gridmixer

Hourly dispatch model of Belgium and its neighbours (France, the Netherlands, Germany-Luxembourg and Great Britain) in [PyPSA](https://pypsa.org), built from public data: one node per bidding zone, linked by the cross-border connections. Any year from 2018.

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

The other sources need no key: Elia Open Data, JAO, Elexon and NESO (Great Britain), World Bank, ECB, EEX, Trading Hub Europe, NaTran, ONS, Gasradar, the UK ETS Authority and powerplantmatching.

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

The scripts also need `pdftotext` (package `poppler-utils`).

- Files that already exist are not downloaded again: delete them to fetch newer data.
- A year that is not complete stops at its last full day of data.
- Missing data are replaced by a substitute, with a warning in `<year>_data_notes.csv`, next to the results.
- The run options `--anchor`, `--maxbex` and `--np-box` need the Elia, scheduled exchanges and JAO download scripts as well. `python -m experiments.phase3_run_pypsa --help` lists all options.

Tests: `uv run pytest`.
