"""Fill the yearly columns of price_signals/be_units.csv for every year with ENTSO-E files.

    python scripts/build_be_units_years.py --download   # fetch the newest EU registry file first
    python scripts/build_be_units_years.py              # local files only

The yearly columns, as for 2022 and 2023 (S1, S20 of be_units_sources.csv):

- capacity_mw_<year>: the unit's line in data/entsoe_be_<year>_capacity_per_unit.csv
  (ENTSO-E 14.1.B); blank when the unit is not in that year's list;
- gen_mwh_<year>: the sum of the unit's columns of data/entsoe_be_<year>_generation_per_plant.csv
  (ENTSO-E 16.1.A, hourly MW over the Brussels calendar year); blank when none of its
  columns is in that year's file;
- ets_t_<year>: the verified emissions of the unit's EU ETS installation (ets_permit) in the
  newest Union Registry file data/raw/eu_ets/verified_emissions_<edition>_en.xlsx; blank when
  the registry has no value (not verified, or the year not yet published).

in_market_from is the first hour with output of a unit that had no output in the first year
with files: from then on the model may run it (dispatch_model.available_capacity).

Empty cells are filled, except in the years typed by hand from the sources (TYPED_YEARS):
those cells are kept, and the script prints where the files now give another value. Rows are
not added: a unit of ENTSO-E's list with output and without a row is printed, to be added by
hand with its sources.
"""

import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT))
from _download_utils import fetch, get  # noqa: E402
from price_signals.fuel_prices import read_xlsx_sheet  # noqa: E402

DATA = ROOT / "data"
REGISTRY = DATA / "raw" / "eu_ets"
UNITS_CSV = ROOT / "price_signals" / "be_units.csv"
REGISTRY_SITE = "https://climate.ec.europa.eu"
REGISTRY_PAGE = REGISTRY_SITE + "/eu-action/eu-emissions-trading-system-eu-ets/union-registry_en"
REGISTRY_LINK = re.compile(r"/document/download/[^\"' ]*filename=verified_emissions_(\d{4})[^\"' ]*\.xlsx")
TYPED_YEARS = (2022, 2023)
NOT_THERMAL = ("Nuclear", "Wind Offshore", "Wind Onshore", "Hydro Pumped Storage", "Energy storage")


def download_registry():
    links = {}
    for found in REGISTRY_LINK.finditer(get(REGISTRY_PAGE).text):
        links[int(found[1])] = REGISTRY_SITE + found[0]
    if len(links) == 0:
        raise ValueError(f"no verified emissions file on {REGISTRY_PAGE}")
    edition = max(links)
    fetch(links[edition], REGISTRY / f"verified_emissions_{edition}_en.xlsx",
          note="EU ETS Union Registry, verified emissions per installation")


def files_years():
    years = []
    for path in sorted(DATA.glob("entsoe_be_*_generation_per_plant.csv")):
        years.append(int(path.name.split("_")[2]))
    return years


def registry_emissions(years):
    """{permit: {year: t CO2}} of the Belgian installations, from the newest registry file."""
    path = sorted(REGISTRY.glob("verified_emissions_*_en.xlsx"))[-1]
    rows = read_xlsx_sheet(path, "data")
    header = rows[1]
    columns = {}
    for letter, name in header.items():
        columns[name] = letter
    print(f"registry: {path.name}")
    emissions = {}
    for row in rows[2:]:
        if row.get(columns["REGISTRY_CODE"]) != "BE":
            continue
        values = {}
        for year in years:
            column = columns.get(f"VERIFIED_EMISSIONS_{year}")
            if column is None:
                continue
            try:
                tonnes = float(row.get(column))
            except (TypeError, ValueError):
                continue  # "n/a", "Excluded", empty
            if tonnes >= 0:  # -1: no verified emissions
                values[year] = tonnes
        emissions[row.get(columns["PERMIT_IDENTIFIER"])] = values
    return emissions


def generation(year):
    g = pd.read_csv(DATA / f"entsoe_be_{year}_generation_per_plant.csv", header=[0, 1, 2], index_col=0)
    g.columns = g.columns.get_level_values(0)
    g.index = pd.to_datetime(g.index, utc=True)
    return g


def unit_output(g, columns):
    """Hourly MW of a unit (its columns present in `g`), or None when none is present."""
    present = []
    for column in columns:
        if column in g.columns:
            present.append(column)
    if len(present) == 0:
        return None
    return g[present].sum(axis=1)


def same_cell(old, new):
    if old == "" and new == "":
        return True
    if old == "" or new == "":
        return False
    return abs(float(old) - float(new)) < 0.01


def main(arguments):
    if "--download" in arguments:
        download_registry()
    years = files_years()
    units = pd.read_csv(UNITS_CSV, dtype=str, keep_default_na=False)
    emissions = registry_emissions(years)
    first_output = {}
    for year in years:
        capacity = pd.read_csv(DATA / f"entsoe_be_{year}_capacity_per_unit.csv", dtype={"eic": str})
        thermal = capacity[~capacity["production_type"].isin(NOT_THERMAL)]
        listed = {}
        for _, line in thermal.iterrows():
            listed[line["eic"]] = str(float(line["capacity_mw"]))
        g = generation(year)
        cells = {f"capacity_mw_{year}": [], f"gen_mwh_{year}": [], f"ets_t_{year}": []}
        for _, unit in units.iterrows():
            cells[f"capacity_mw_{year}"].append(listed.get(unit["eic"], ""))
            output = unit_output(g, unit["entsoe_generation_columns"].split(";"))
            if output is None:
                cells[f"gen_mwh_{year}"].append("")
            else:
                cells[f"gen_mwh_{year}"].append(f"{output.sum():.3f}")
                running = output[output > 0]
                if unit["unit"] not in first_output and len(running) > 0:
                    first_output[unit["unit"]] = (year, running.index[0])
            tonnes = emissions.get(unit["ets_permit"], {}).get(year)
            if tonnes is None:
                cells[f"ets_t_{year}"].append("")
            else:
                cells[f"ets_t_{year}"].append(f"{tonnes:.0f}")
        for column, values in cells.items():
            if column not in units.columns:
                units[column] = values
                continue
            for number, value in enumerate(values):
                kept = units.at[number, column]
                if kept == "" and year not in TYPED_YEARS:
                    units.at[number, column] = value
                elif not same_cell(kept, value):
                    print(f"  kept {units.at[number, 'unit']} {column} = {kept!r}; the files give {value!r}")
        # units of ENTSO-E's list with output but without a row
        for eic in listed:
            if eic not in set(units["eic"]):
                print(f"  {year}: {eic} is in ENTSO-E's list and not in the table (add it by hand if it ran)")
    starts = []
    for _, unit in units.iterrows():
        found = first_output.get(unit["unit"])
        if found is None or found[0] == years[0]:
            starts.append("")
        else:
            starts.append(f"{found[1]:%Y-%m-%d %H:%M}+00:00")
    units["in_market_from"] = starts

    order = []
    for column in units.columns:
        if column.startswith(("capacity_mw_", "ets_t_", "gen_mwh_")) or column == "in_market_from":
            continue
        order.append(column)
        if column == "year_sources":
            order.append("in_market_from")
            for year in sorted(years):
                order.append(f"capacity_mw_{year}")
        if column == "ets_match_note":
            for year in sorted(years):
                order.append(f"ets_t_{year}")
                order.append(f"gen_mwh_{year}")
    units = units[order]
    units.to_csv(UNITS_CSV, index=False, lineterminator="\n")
    print(f"saved {UNITS_CSV.relative_to(ROOT)}: {len(units)} units, years {years[0]}-{years[-1]}")


if __name__ == "__main__":
    main(sys.argv[1:])
