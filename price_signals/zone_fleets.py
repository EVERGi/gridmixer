"""
Dispatchable fleets of the 5-zone PyPSA model: efficiency tranches, emission factors and
hourly marginal costs (PLAN.md Phase 3 option (c), WP3; design temp_phase3_log.md 5.81).

- Capacity per ENTSO-E type comes from ENTSO-E 14.1.A (GB: the REMIT unit list);
  powerplantmatching (pinned commit, data/raw/powerplantmatching/) only gives the shares
  within a type (5.68 item 3): units of the zone (DE + LU together; GB without Northern
  Ireland) that are not retired before the year and have a commissioning year.
- Tranche = (technology class, commissioning decade). Gas/oil technology from
  powerplantmatching `Technology`: CCGT -> ccgt, OCGT and Combustion Engine -> ocgt,
  Steam Turbine -> steam (DIW "GasSteam and OilSteam"); unknown -> ccgt (gas) / steam
  (oil). A technology class under MIN_SHARE of the type's capacity is merged into the
  largest class; decade bins under MIN_SHARE are merged into the neighbouring bin with
  the closest mean year.
- Efficiency = DIW DD72 (Egerer et al. 2014) Table 21, linear in the tranche's
  capacity-weighted mean commissioning year (held flat outside 1950-2010).
- Emission factor = IPCC 2006 Table 2.2 fuel factor / efficiency (t CO2/MWh_el).
- Marginal cost (EUR/MWh_el) = fuel price / eta + CO2 price x fuel factor / eta
  (+ Carbon Price Support / eta in GB) + variable O&M (DIW DD72 Table 10).
- BE keeps option (a): its 10 merit CCGTs, one tranche each, with the measured rate
  (EU ETS t / ENTSO-E MWh); their eta = IPCC gas factor / measured rate, so cost and
  emissions use one efficiency.
"""
from __future__ import annotations

import glob
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals.fuel_prices import IPCC_T_CO2_PER_MWH
from price_signals.zone_inputs import DISPATCHABLE

ROOT = Path(__file__).resolve().parents[1]
PPM_DIR = ROOT / "data" / "raw" / "powerplantmatching"
MIN_SHARE = 0.05

# DIW DD72 Table 21, efficiency (%) by commissioning year
DIW_TABLE21 = {
    "nuclear": dict(zip(range(1950, 2011, 10), [33.0] * 7)),
    "lignite": dict(zip(range(1950, 2011, 10), [29.0, 32.0, 35.0, 38.0, 41.0, 44.0, 47.0])),
    "coal": dict(zip(range(1950, 2011, 10), [29.6, 32.8, 35.9, 39.1, 42.3, 45.5, 48.7])),
    "ccgt": dict(zip(range(1950, 2011, 10), [20.0, 26.7, 33.3, 40.0, 46.7, 53.3, 60.0])),
    "steam": dict(zip(range(1950, 2011, 10), [30.6, 33.8, 36.9, 40.1, 43.3, 46.5, 49.7])),
    "ocgt": dict(zip(range(1950, 2011, 10), [24.7, 27.3, 29.9, 32.5, 35.1, 37.7, 40.3])),
}
# DIW DD72 Table 10, variable O&M EUR/MWh_el (Schroeder et al. 2012); gas 3.00-4.00 -> midpoint
VOM = {"nuclear": 8.0, "lignite": 7.0, "hard_coal": 6.0, "gas": 3.5, "oil": 3.0}
FUEL_PRICE_COLUMN = {"nuclear": "uranium", "lignite": "lignite", "hard_coal": "hard_coal",
                     "oil": "oil"}   # gas: gas_{zone}
PPM_FUEL = {"Fossil Gas": "Natural Gas", "Fossil Hard coal": "Hard Coal",
            "Fossil Brown coal/Lignite": "Lignite", "Fossil Oil": "Oil", "Nuclear": "Nuclear"}
PPM_COUNTRIES = {"BE": ["Belgium"], "FR": ["France"], "NL": ["Netherlands"],
                 "DE_LU": ["Germany", "Luxembourg"], "GB": ["United Kingdom"]}
DECADES = [(-np.inf, 1970, "<1970"), (1970, 1980, "1970s"), (1980, 1990, "1980s"),
           (1990, 2000, "1990s"), (2000, 2010, "2000s"), (2010, np.inf, ">=2010")]


def diw_eta(tech: str, year: float) -> float:
    t = DIW_TABLE21[tech]
    ys = np.array(sorted(t))
    return float(np.interp(year, ys, [t[y] for y in ys])) / 100.0


def tech_class(fuel: str, technology) -> str:
    if fuel == "nuclear":
        return "nuclear"
    if fuel == "lignite":
        return "lignite"
    if fuel == "hard_coal":
        return "coal"
    if technology == "CCGT":
        return "ccgt"
    if technology in ("OCGT", "Combustion Engine"):
        return "ocgt"
    if technology == "Steam Turbine":
        return "steam"
    return "ccgt" if fuel == "gas" else "steam"


def ppm_path() -> Path:
    files = sorted(glob.glob(str(PPM_DIR / "powerplants_*.csv")))
    if not files:
        raise FileNotFoundError(f"no powerplantmatching file in {PPM_DIR}")
    return Path(files[-1])


def ppm_units(zone: str, year: int, ppm: pd.DataFrame | None = None) -> pd.DataFrame:
    """powerplantmatching units of the dispatchable types in `zone`, live in `year`
    (DateOut empty or >= year). Adds entsoe_type. DateIn may be NaN (reported, not used
    for shares)."""
    if ppm is None:
        ppm = pd.read_csv(ppm_path(), usecols=["Name", "Fueltype", "Technology", "Country", "Capacity",
                                               "DateIn", "DateOut", "lat", "lon"])
    u = ppm[ppm["Country"].isin(PPM_COUNTRIES[zone]) & ppm["Fueltype"].isin(PPM_FUEL.values())].copy()
    if zone == "GB":   # Northern Ireland is in the all-island market, not in GB
        u = u[~((u["lat"] > 54.0) & (u["lon"] < -5.4))]
    u = u[u["DateOut"].isna() | (u["DateOut"] >= year)]
    u = u[u["DateIn"].isna() | (u["DateIn"] <= year)]
    inv = {v: k for k, v in PPM_FUEL.items()}
    u["entsoe_type"] = u["Fueltype"].map(inv)
    return u


def _bin(year: float) -> int:
    for i, (lo, hi, _) in enumerate(DECADES):
        if lo <= year < hi:
            return i
    raise ValueError(year)


def tranches_for_type(units: pd.DataFrame, fuel: str, min_share: float = MIN_SHARE) -> pd.DataFrame:
    """Shares within one ENTSO-E type: columns tech, bins (label), share, mean_year,
    eta. `units` = powerplantmatching rows of that type with DateIn."""
    u = units.dropna(subset=["DateIn"]).copy()
    if u.empty or u["Capacity"].sum() <= 0:
        raise ValueError(f"no powerplantmatching units with a commissioning year for {fuel}")
    u["tech"] = [tech_class(fuel, t) for t in u["Technology"]]
    tech_share = u.groupby("tech")["Capacity"].sum() / u["Capacity"].sum()
    largest = tech_share.idxmax()
    u.loc[u["tech"].map(tech_share) < min_share, "tech"] = largest
    u["bin"] = [_bin(y) for y in u["DateIn"]]
    total = u["Capacity"].sum()
    rows = []
    for tech, g in u.groupby("tech"):
        groups = [{"bins": [b], "cap": x["Capacity"].sum(),
                   "year_cap": (x["DateIn"] * x["Capacity"]).sum()} for b, x in g.groupby("bin")]
        while len(groups) > 1:
            shares = [gr["cap"] / total for gr in groups]
            i = int(np.argmin(shares))
            if shares[i] >= min_share:
                break
            my = groups[i]["year_cap"] / groups[i]["cap"]
            nbrs = [j for j in (i - 1, i + 1) if 0 <= j < len(groups)]
            j = min(nbrs, key=lambda k: abs(groups[k]["year_cap"] / groups[k]["cap"] - my))
            a, b = sorted((i, j))
            merged = {"bins": groups[a]["bins"] + groups[b]["bins"], "cap": groups[a]["cap"] + groups[b]["cap"],
                      "year_cap": groups[a]["year_cap"] + groups[b]["year_cap"]}
            groups = groups[:a] + [merged] + groups[b + 1:]
        for gr in groups:
            mean_year = gr["year_cap"] / gr["cap"]
            label = DECADES[min(gr["bins"])][2] if len(gr["bins"]) == 1 else \
                f"{DECADES[min(gr['bins'])][2]}-{DECADES[max(gr['bins'])][2]}"
            rows.append({"tech": tech, "bins": label, "share": gr["cap"] / total,
                         "mean_year": round(mean_year, 1), "eta": diw_eta(tech, mean_year)})
    return pd.DataFrame(rows)


def types_with_plants(zone: str, year: int, types) -> list[str]:
    """The `types` (ENTSO-E names) with a dated powerplantmatching unit in `zone` that year."""
    dated = ppm_units(zone, year).dropna(subset=["DateIn"])
    capacity = dated.groupby("entsoe_type")["Capacity"].sum()
    out = []
    for t in types:
        if capacity.get(t, 0.0) > 0:
            out.append(t)
    return out


def zone_tranches(zone: str, year: int, types, ppm: pd.DataFrame | None = None) -> pd.DataFrame:
    """Tranche table for the dispatchable `types` (ENTSO-E names) of `zone`:
    id, zone, entsoe_type, fuel, tech, bins, share, mean_year, eta, ef_t_per_mwh_el, vom.
    Also columns ppm_mw_dated / ppm_mw_undated (coverage of the shares)."""
    u = ppm_units(zone, year, ppm)
    out = []
    for t in types:
        fuel = DISPATCHABLE[t]
        ut = u[u["entsoe_type"] == t]
        tr = tranches_for_type(ut, fuel)
        tr.insert(0, "entsoe_type", t)
        tr.insert(1, "fuel", fuel)
        tr["ppm_mw_dated"] = ut["Capacity"][ut["DateIn"].notna()].sum()
        tr["ppm_mw_undated"] = ut["Capacity"][ut["DateIn"].isna()].sum()
        out.append(tr)
    df = pd.concat(out, ignore_index=True)
    df.insert(0, "zone", zone)
    df["ef_t_per_mwh_el"] = [IPCC_T_CO2_PER_MWH[f] / e for f, e in zip(df["fuel"], df["eta"])]
    df["vom"] = df["fuel"].map(VOM)
    df.insert(0, "id", [f"{zone}|{f}|{t}|{b}" for f, t, b in zip(df["fuel"], df["tech"], df["bins"])])
    if df["id"].duplicated().any():
        raise ValueError(f"duplicate tranche ids in {zone}")
    return df


def be_merit_tranches(units: pd.DataFrame) -> pd.DataFrame:
    """Option (a)'s merit CCGTs as tranches (units = load_units(year, 'measured') merit rows)."""
    rate = units["ef_g_per_kwh"].to_numpy(float) / 1000.0          # t/MWh_el
    df = pd.DataFrame({"id": [f"BE|gas|unit|{u}" for u in units["unit"]], "zone": "BE",
                       "entsoe_type": "Fossil Gas", "fuel": "gas", "tech": "unit", "bins": units["unit"].to_numpy(),
                       "share": np.nan, "mean_year": units["commissioning_year"].to_numpy(float),
                       "eta": IPCC_T_CO2_PER_MWH["gas"] / rate, "ef_t_per_mwh_el": rate,
                       "vom": VOM["gas"], "ppm_mw_dated": np.nan, "ppm_mw_undated": np.nan})
    return df


def marginal_cost(tranches: pd.DataFrame, prices: pd.DataFrame) -> pd.DataFrame:
    """Hourly marginal cost per tranche (EUR/MWh_el); prices = fuel_prices.hourly_prices()."""
    out = {}
    for r in tranches.itertuples(index=False):
        col = f"gas_{r.zone}" if r.fuel == "gas" else FUEL_PRICE_COLUMN[r.fuel]
        co2 = prices["co2_gb"] if r.zone == "GB" else prices["co2_eu"]
        cost = prices[col] / r.eta + co2 * r.ef_t_per_mwh_el + r.vom
        if r.zone == "GB":
            cost = cost + prices[f"cps_{r.fuel}"] / r.eta
        out[r.id] = cost
    return pd.DataFrame(out, index=prices.index)
