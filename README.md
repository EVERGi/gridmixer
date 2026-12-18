# gridmixer

Hourly dispatch model of Belgium and its neighbours (France, the Netherlands, Germany-Luxembourg and Great Britain) in [PyPSA](https://pypsa.org), built from public data: one node per bidding zone, linked by the cross-border connections. Written for 2022 and 2023.

The model was written by [Elie](https://github.com/eliejoefarah) for his master's thesis ([belgian-demand-shifting-price-signals](https://github.com/eliejoefarah/belgian-demand-shifting-price-signals)), from which this repository is forked.

## Installation

Python 3.11 to 3.14. From the repository root, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

With pip instead: `pip install -e . pytest`.

## API keys

Only the ENTSO-E scripts need a key (`download_entsoe_generation.py`, `download_entsoe_neighbours.py`, `download_be_scheduled_exchanges.py`):

1. Create an account on the [ENTSO-E Transparency Platform](https://transparency.entsoe.eu) and ask for access to its API, as described in [ENTSO-E's help article](https://transparencyplatform.zendesk.com/hc/en-us/articles/12845911031188).
2. Save the token in `entsoe_tokens.json` in the repository root (ignored by git):

   ```json
   {"api_key": "your token"}
   ```

The other sources need no key: Elia Open Data, JAO, Elexon and NESO (Great Britain), World Bank, ECB, Trading Hub Europe, NaTran, ONS, Gasradar, the UK ETS Authority, DESNZ, NISRA, euets.info and powerplantmatching.

## Files added by hand

No script downloads these five price files yet:

- `data/prices/eex_eua_auction_daily_2022_2023.csv`: EU carbon auction prices from EEX (European Energy Exchange)
- `data/prices/uk_ets_auctions_2021_2023.csv`: UK carbon auction prices
- `data/prices/uk_ets_ccm_monthly_avg_2021_2023.csv`: UK carbon monthly average prices (cost containment mechanism)
- `data/raw/energymap_eex_gas_hub_spot_<date>.csv`: EEX gas hub spot prices from [Energy Map](https://energy-map.info), which needs an account
- `data/raw/gas/eex_egsi_day_45days_wayback_20230123.csv`: archived EEX EGSI Day gas prices (Internet Archive)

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

python scripts/build_pypsa_inputs.py 2023
python -m experiments.phase3_run_pypsa 2023
python -m experiments.phase3_validate_pypsa
```

The run options `--anchor`, `--maxbex` and `--np-box` also need `scripts/download_elia.py 2023`, `scripts/download_be_scheduled_exchanges.py 2023 2023`, `scripts/download_jao_maxbex.py 2023` and `scripts/download_jao_minmax_np.py 2023`; `python -m experiments.phase3_run_pypsa --help` lists all options.

Tests: `uv run pytest`.
