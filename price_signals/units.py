"""
Belgian thermal units >= 100 MW for the Phase 3 merit-order dispatch model.

Inputs (hand-built, every cell sourced):
- be_units.csv: one row per ENTSO-E production unit (EIC) that is not nuclear,
  wind or pumped storage. `role` = "merit" (dispatchable, ranked by efficiency)
  or "fixed" (held at its observed output, never marginal). Source ids point
  to be_units_sources.csv, which holds the citation, URL and a verbatim quote.
- be_units_sources.csv.

Emission rate per merit unit, `method` of load_units (decided 9 Nov,
temp_phase3_log.md 5.28-5.30):
- "measured" (MAIN RUN): g/kWh = EU ETS verified emissions of the unit's
  installation [S20] / the unit's ENTSO-E generation [S1], same year. If that
  year's ETS value is blank, the nearest year with one is used (of two equally
  near years, the earlier); DIW only if no year has one. Column `ef_basis` says
  which was used.
- "diw" (comparison / sensitivity): from the efficiency below.
- "pglib" (comparison): PGLib-CO2 CCGT class, 362.1 g/kWh for every CCGT.

Years: the table holds finished years only, 2017-2025 (2022 and 2023 typed from the
sources, the others filled by scripts/build_be_units_years.py). load_units(year)
returns the units with output that year: gen_mwh_<year> > 0 for a year of the table;
for a later year, output in its downloaded ENTSO-E file, and the rate of the latest
measured year. The capacities are in the ENTSO-E files (dispatch_model.unit_capacity).

Derived here (not typed into the CSV, so they cannot drift from their source):
- efficiency eta = DIW Data Documentation 72 (Egerer et al. 2014) Table 21
  [S17], CCGT column, linearly interpolated between its decade rows (the rows
  are themselves linear: +6.67 points per decade); years after 2010, the last
  row, are held at 60.0 % (no extrapolation beyond the source).
- emission factor g/kWh_el = gas CO2 per MWh of fuel / eta, with IPCC 2006
  Vol. 2 Ch. 2 Table 2.2 [S18]: 56 100 kg CO2/TJ (net calorific basis)
  = 0.20196 t CO2/MWh_fuel.

Decisions behind this (PLAN.md Phase 3, temp_phase3_log.md 5.8, 5.21, 5.26, 5.28-5.30).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from price_signals.emission_factors import PGLIB_CO2_FACTORS

HERE = Path(__file__).parent
DATA = HERE.parent / "data"
UNITS_CSV = HERE / "be_units.csv"
SOURCES_CSV = HERE / "be_units_sources.csv"

# [S17] DIW DD72 Table 21, CCGT column, efficiency in % by commissioning year.
DIW_TABLE21_CCGT = {1950: 20.0, 1960: 26.7, 1970: 33.3, 1980: 40.0,
                    1990: 46.7, 2000: 53.3, 2010: 60.0}
# Same table, OCGT column (for open-cycle units, e.g. a sensitivity block).
DIW_TABLE21_OCGT = {1950: 24.7, 1960: 27.3, 1970: 29.9, 1980: 32.5,
                    1990: 35.1, 2000: 37.7, 2010: 40.3}

# [S18] IPCC 2006 natural gas default, kg CO2 per TJ of fuel (net calorific).
GAS_KG_CO2_PER_TJ = 56_100.0
GAS_T_CO2_PER_MWH_FUEL = GAS_KG_CO2_PER_TJ * 3.6e-3 / 1000.0  # 1 MWh = 3.6 GJ = 3.6e-3 TJ

ROLES = {"merit", "fixed"}


def diw_efficiency(year: float, table: dict[int, float] = DIW_TABLE21_CCGT) -> float:
    """Efficiency (0-1) for a commissioning year from DIW DD72 Table 21.

    Linear between the table's decade rows; held at the first/last row
    outside 1950-2010 (no extrapolation beyond the source).
    """
    years = np.array(sorted(table))
    vals = np.array([table[y] for y in years])
    return float(np.interp(year, years, vals)) / 100.0


def emission_factor_g_per_kwh(eta: float) -> float:
    """Direct CO2 per kWh of electricity for a gas unit of efficiency eta (0-1)."""
    if not 0 < eta <= 1:
        raise ValueError(f"efficiency must be in (0, 1], got {eta}")
    return GAS_T_CO2_PER_MWH_FUEL / eta * 1000.0  # t/MWh_el -> g/kWh_el


def load_sources() -> pd.DataFrame:
    return pd.read_csv(SOURCES_CSV, dtype=str).set_index("id")


METHODS = {"measured", "diw", "pglib"}


def table_years() -> tuple[int, ...]:
    """The years with an ETS column in be_units.csv."""
    years = []
    for column in pd.read_csv(UNITS_CSV, nrows=0).columns:
        if column.startswith("ets_t_"):
            years.append(int(column.removeprefix("ets_t_")))
    return tuple(sorted(years))


YEARS = table_years()


def nearest_first(year: int) -> list[int]:
    """The other years of the table, nearest to `year` first (the earlier of two equally near)."""
    others = []
    for other in YEARS:
        if other != year:
            others.append((abs(other - year), other))
    others.sort()
    return [other for _, other in others]


def measured_g_per_kwh(units: pd.DataFrame, year: int) -> pd.Series:
    """ETS t CO2 / ENTSO-E MWh x 1000 for `year`; NaN where the ETS cell is blank or
    the unit has no output that year."""
    generation = units[f"gen_mwh_{year}"].where(units[f"gen_mwh_{year}"] > 0)
    return units[f"ets_t_{year}"] / generation * 1000.0


def has_output(units: pd.DataFrame, year: int) -> list[bool]:
    """Whether each unit has output in the ENTSO-E file of `year` (a year after the table)."""
    g = pd.read_csv(DATA / f"entsoe_be_{year}_generation_per_plant.csv",
                    header=[0, 1, 2], index_col=0)
    g.columns = g.columns.get_level_values(0)
    out = []
    for columns in units["generation_columns"]:
        total = 0.0
        for column in columns:
            if column in g.columns:
                total += g[column].sum()
        out.append(total > 0)
    return out


def load_units(year: int = 2023, method: str = "measured",
               eta_shift: float = 0.0) -> pd.DataFrame:
    """The unit list with derived columns.

    year: the run year (picks the measured rate and the units with output): one of YEARS,
    or a later year whose ENTSO-E files are downloaded.
    method: "measured" (main), "diw" or "pglib" (see module docstring).
    eta_shift: added to every merit unit's DIW efficiency (e.g. +-0.02 or
    0.03 for the sensitivity in PLAN.md); used by method="diw" and by the
    DIW fallback of "measured".

    Added columns: eta_diw, eta_diw_low / eta_diw_high (from year_low /
    year_high), eta (= eta_diw + eta_shift), ef_diw_g_per_kwh,
    ef_measured_<year> for each of YEARS, ef_g_per_kwh (the rate used),
    ef_basis (where it came from) and generation_columns (list). Fixed units
    get NaN rates: they are never marginal, so no rate is assumed for them.
    Raises if a role is unknown, a merit unit has no commissioning year or
    source, or a cited source id is missing from be_units_sources.csv.
    """
    if year not in YEARS and year < max(YEARS):
        raise ValueError(f"year must be one of {YEARS} or later, got {year}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {sorted(METHODS)}, got {method!r}")
    units = pd.read_csv(UNITS_CSV, dtype={"eic": str})
    sources = load_sources()

    bad_roles = set(units["role"]) - ROLES
    if bad_roles:
        raise ValueError(f"unknown role(s) in {UNITS_CSV.name}: {bad_roles}")
    if units["eic"].duplicated().any():
        raise ValueError(f"duplicate EIC in {UNITS_CSV.name}")

    for col in ("year_sources", "operator_efficiency_source", "ets_source"):
        for cell in units[col].dropna():
            missing = set(cell.split(";")) - set(sources.index)
            if missing:
                raise ValueError(f"{col} cites unknown source id(s) {missing}")

    merit = units["role"] == "merit"
    for col in ("commissioning_year", "year_low", "year_high", "year_sources"):
        if units.loc[merit, col].isna().any():
            raise ValueError(f"merit unit(s) without {col}: "
                             f"{units.loc[merit & units[col].isna(), 'unit'].tolist()}")

    units["generation_columns"] = units["entsoe_generation_columns"].str.split(";")
    for col, ycol in (("eta_diw", "commissioning_year"),
                      ("eta_diw_low", "year_low"), ("eta_diw_high", "year_high")):
        units[col] = [diw_efficiency(y) if m else np.nan
                      for y, m in zip(units[ycol], merit)]
    units["eta"] = units["eta_diw"] + eta_shift
    units["ef_diw_g_per_kwh"] = [emission_factor_g_per_kwh(e) if m else np.nan
                                 for e, m in zip(units["eta"], merit)]
    for y in YEARS:
        units[f"ef_measured_{y}"] = measured_g_per_kwh(units, y).where(merit)

    if method == "diw":
        units["ef_g_per_kwh"] = units["ef_diw_g_per_kwh"]
        units["ef_basis"] = np.where(merit, "diw", "fixed")
    elif method == "pglib":
        units["ef_g_per_kwh"] = np.where(merit, PGLIB_CO2_FACTORS["CCGT"], np.nan)
        units["ef_basis"] = np.where(merit, "pglib CCGT", "fixed")
    else:
        if year in YEARS:
            rate = units[f"ef_measured_{year}"].copy()
        else:
            rate = pd.Series(np.nan, index=units.index)
        basis = pd.Series(f"measured {year}", index=units.index)
        for other in nearest_first(year):
            blank = rate.isna() & units[f"ef_measured_{other}"].notna()
            rate[blank] = units.loc[blank, f"ef_measured_{other}"]
            basis[blank] = f"measured {other} (ETS {year} blank)"
        no_ets = rate.isna()
        rate[no_ets] = units.loc[no_ets, "ef_diw_g_per_kwh"]
        basis[no_ets] = "diw (no ETS value)"
        basis[~merit] = "fixed"
        units["ef_g_per_kwh"] = rate
        units["ef_basis"] = basis
    if year in YEARS:
        produced = units[f"gen_mwh_{year}"] > 0
    else:
        produced = has_output(units, year)
    return units[produced].reset_index(drop=True)
