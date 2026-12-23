"""
Observed hourly data per zone for the 5-zone PyPSA model (PLAN.md Phase 3 option (c), WP2).

Raw sources (downloaded by scripts/download_entsoe_*.py and scripts/download_gb.py):
- BE, FR, NL, DE_LU: ENTSO-E generation per type ("Actual Aggregated"; "Actual
  Consumption" = storage pumping and other own use, treated as load), actual load,
  physical flows per border and direction, unavailability of generation units (15.1).
- GB (not on ENTSO-E after Brexit, temp_phase3_log.md 5.67): Elexon FUELHH (generation by
  fuel incl. one column per interconnector, + = import into GB), NESO historic demand
  (ND, embedded wind and solar, pumping), Elexon REMIT (unit outages and the GB unit list,
  decision Q2 = A, 5.81).

Conventions (as option (a), dispatch_model.py): hourly, hour-beginning UTC index of the
Brussels calendar year; 15-min / half-hourly values are averaged to the hour; empty
generation cells count as 0; whole missing hours are interpolated linearly up to
MAX_GAP_H hours (longer gaps stay NaN and are reported / filled by the caller).
Outages: exact duplicates and Cancelled/Withdrawn (ENTSO-E) or Dismissed (REMIT) dropped,
latest revision per mrid kept, lost MW = normal - available, weighted by the share of
each hour the outage covers.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
GB_RAW = DATA / "raw" / "gb"

ZONES = ("BE", "FR", "NL", "DE_LU", "GB")
# modelled borders (one pair each; links in both directions)
BORDERS = (("BE", "FR"), ("BE", "NL"), ("BE", "DE_LU"), ("BE", "GB"),
           ("FR", "DE_LU"), ("FR", "GB"), ("NL", "DE_LU"), ("NL", "GB"))
# ENTSO-E neighbours per zone (download scripts); those not in ZONES are the boundary
ENTSOE_NEIGHBOURS = {
    "BE": ["FR", "NL", "DE_LU", "GB"],
    "FR": ["BE", "CH", "DE_LU", "ES", "GB", "IT_NORD"],
    "NL": ["BE", "DE_LU", "GB", "NO_2", "DK_1"],
    "DE_LU": ["AT", "BE", "CH", "CZ", "DK_1", "DK_2", "FR", "NO_2", "NL", "PL", "SE_4"],
}
# Elexon FUELHH interconnector columns -> counterpart zone (None = boundary)
# (INTELE: misspelt INTELEC, in 2021 only and always 0)
GB_INTERCONNECTORS = {"INTFR": "FR", "INTIFA2": "FR", "INTELEC": "FR", "INTELE": "FR", "INTNEM": "BE",
                      "INTNED": "NL", "INTIRL": None, "INTEW": None, "INTNSL": None,
                      "INTVKL": None, "INTGRNL": None}
# dispatchable ENTSO-E production types -> fuel key (everything else: fixed at observed)
DISPATCHABLE = {"Nuclear": "nuclear", "Fossil Gas": "gas", "Fossil Hard coal": "hard_coal",
                "Fossil Brown coal/Lignite": "lignite", "Fossil Oil": "oil"}
# FUELHH dispatchable fuels -> ENTSO-E type names (GB gas = CCGT + OCGT, as ENTSO-E "Fossil Gas")
GB_FUELHH_TYPES = {"CCGT": "Fossil Gas", "OCGT": "Fossil Gas", "COAL": "Fossil Hard coal",
                   "NUCLEAR": "Nuclear", "OIL": "Fossil Oil", "BIOMASS": "Biomass",
                   "NPSHYD": "Hydro Run-of-river and pondage", "PS": "Hydro Pumped Storage",
                   "WIND": "Wind", "OTHER": "Other"}
MAX_GAP_H = 6


# ---------------------------------------------------------------- generic helpers
def to_hourly(obj: pd.DataFrame | pd.Series, index: pd.DatetimeIndex):
    """Mean per UTC hour, aligned on `index` (missing hours -> NaN)."""
    obj = obj.copy()
    obj.index = pd.to_datetime(obj.index, utc=True)
    obj = obj[~obj.index.duplicated(keep="last")].sort_index()
    return obj.resample("1h").mean().reindex(index)


def fill_short_gaps(obj, max_gap_h: int = MAX_GAP_H):
    """Linear interpolation of NaN runs of at most max_gap_h hours (inside the series);
    longer runs stay NaN. Returns (filled, number of filled values)."""
    def one(s: pd.Series) -> pd.Series:
        isna = s.isna()
        run_id = (isna != isna.shift()).cumsum()
        run_len = isna.groupby(run_id).transform("sum")
        interp = s.interpolate(limit_area="inside")
        return s.where(~(isna & (run_len <= max_gap_h)), interp)
    filled = obj.apply(one) if isinstance(obj, pd.DataFrame) else one(obj)
    n = int(obj.isna().to_numpy().sum() - filled.isna().to_numpy().sum())
    return filled, n


def segment_hourly_mean(start: np.ndarray, end: np.ndarray, value: np.ndarray,
                        index: pd.DatetimeIndex) -> np.ndarray:
    """Hourly mean of a sum of piecewise-constant segments [start, end) of `value` MW.

    F(t) = sum_i v_i * (min(max(t, s_i), e_i) - s_i) is the integral up to t; the mean
    over [t0, t0 + 1h) is (F(t0 + 1h) - F(t0)) / 3600. F is evaluated for all hour
    boundaries at once with sorted cumulative sums (O((N + T) log N)).
    start, end: int seconds since epoch (UTC); value: MW."""
    start, end, value = (np.asarray(a, dtype=np.float64) for a in (start, end, value))
    keep = (end > start) & (value != 0) & np.isfinite(value)
    start, end, value = start[keep], end[keep], value[keep]
    ts = epoch_s(index)
    t = np.append(ts, ts[-1] + 3600).astype(np.float64)

    def part(points):
        order = np.argsort(points)
        p, v = points[order], value[order]
        cv, cvp = np.concatenate([[0.0], np.cumsum(v)]), np.concatenate([[0.0], np.cumsum(v * p)])
        k = np.searchsorted(p, t, side="right")
        return t * cv[k] - cvp[k]          # sum_{p_i <= t} v_i (t - p_i)

    F = part(start) - part(end)
    return np.diff(F) / 3600.0


def lost_mw_by(segments: pd.DataFrame, key: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Hourly mean MW lost per value of `key` (segments: start, end UTC, lost_mw)."""
    out = {}
    for k, g in segments.groupby(key):
        out[k] = segment_hourly_mean(epoch_s(g["start"]), epoch_s(g["end"]), g["lost_mw"].to_numpy(), index)
    return pd.DataFrame(out, index=index)


def epoch_s(t) -> np.ndarray:
    """UTC seconds since epoch for tz-aware timestamps, whatever their pandas unit."""
    t = pd.DatetimeIndex(t)
    return ((t - pd.Timestamp(0, tz="UTC")) // pd.Timedelta(seconds=1)).to_numpy(dtype=np.int64)


# ---------------------------------------------------------------- ENTSO-E (BE, FR, NL, DE_LU)
def _tag(zone: str) -> str:
    return zone.lower()


def entsoe_generation(zone: str, year: int, index: pd.DatetimeIndex):
    """(generation by type, consumption by type), hourly MW, empty cells = 0, whole
    missing hours interpolated (<= MAX_GAP_H). Also returns the number of filled hours."""
    g = pd.read_csv(DATA / f"entsoe_{_tag(zone)}_{year}_generation.csv", header=[0, 1], index_col=0)
    out = []
    for kind in ("Actual Aggregated", "Actual Consumption"):
        cols = [c for c in g.columns if c[1] == kind]
        df = g[cols].copy()
        df.columns = [c[0] for c in cols]
        df = df.T.groupby(level=0).sum(min_count=1).T          # duplicate type columns
        h = to_hourly(df, index)
        missing_row = h.isna().all(axis=1)
        h = h.fillna(0.0)
        h.loc[missing_row] = np.nan
        out.append(h)
    gen, cons = out
    gen, n_gen = fill_short_gaps(gen)
    cons, _ = fill_short_gaps(cons)
    return gen, cons, n_gen // max(gen.shape[1], 1)


def entsoe_load(zone: str, year: int, index: pd.DatetimeIndex):
    l = pd.read_csv(DATA / f"entsoe_{_tag(zone)}_{year}_load.csv", index_col=0).iloc[:, 0]
    h, n = fill_short_gaps(to_hourly(l, index))
    return h, n


def entsoe_capacity(zone: str, year: int) -> pd.Series:
    """Installed capacity per type (ENTSO-E 14.1.A), MW."""
    return pd.read_csv(DATA / f"entsoe_{_tag(zone)}_{year}_installed_capacity_per_type.csv",
                       index_col=0).iloc[0].dropna()


def entsoe_flow(a: str, b: str, year: int, index: pd.DatetimeIndex) -> pd.Series:
    """Physical flow a -> b, hourly MW (NaN where missing). From data/entsoe_flows/ if
    present, else from BE's imports/exports files."""
    f = DATA / "entsoe_flows" / f"{year}_{a}_{b}.csv"
    if f.exists():
        s = pd.read_csv(f, index_col=0).iloc[:, 0]
    elif a == "BE":
        s = pd.read_csv(DATA / f"entsoe_be_{year}_exports.csv", index_col=0)[b]
    elif b == "BE":
        s = pd.read_csv(DATA / f"entsoe_be_{year}_imports.csv", index_col=0)[a]
    else:
        raise FileNotFoundError(f"no flow file for {a} -> {b} {year}")
    return to_hourly(s.astype(float), index).rename(f"{a}->{b}")   # an empty file reads as text


def entsoe_outages(zone: str, year: int) -> pd.DataFrame:
    """ENTSO-E unavailability, cleaned as option (a) (dispatch_model.load_outages):
    exact duplicates, Cancelled/Withdrawn dropped, latest revision per mrid; lost_mw =
    nominal_power - avail_qty (>= 0); rows without a quantity are dropped."""
    o = pd.read_csv(DATA / f"entsoe_{_tag(zone)}_{year}_unavailability.csv").drop_duplicates()
    o = o[~o["docstatus"].isin(["Cancelled", "Withdrawn"])]
    o = o[o["revision"] == o.groupby("mrid")["revision"].transform("max")].copy()
    o["start"], o["end"] = pd.to_datetime(o["start"], utc=True), pd.to_datetime(o["end"], utc=True)
    o["lost_mw"] = (o["nominal_power"] - o["avail_qty"]).clip(lower=0)
    return o.dropna(subset=["lost_mw", "plant_type"])


def day_ahead_price(zone: str, year: int, index: pd.DatetimeIndex) -> pd.Series:
    """ENTSO-E day-ahead price, hourly EUR/MWh (validation only). The files miss 31 Dec
    00:00 and carry 1 Jan of the next year (temp_phase3_log.md 5.78): reindexing drops
    the extra row, the one-hour gap is interpolated."""
    s = pd.read_csv(DATA / f"entsoe_{_tag(zone)}_{year}_day_ahead_prices.csv", index_col=0).iloc[:, 0]
    return fill_short_gaps(to_hourly(s, index))[0].rename(zone)


# ---------------------------------------------------------------- GB (Elexon, NESO)
def gb_fuelhh(year: int, index: pd.DatetimeIndex):
    """Elexon FUELHH, hourly MW per fuel type (incl. INT* interconnector columns).
    Duplicate (startTime, fuelType) rows: the latest publishTime is kept."""
    js = json.loads((GB_RAW / f"elexon_fuelhh_{year}.json").read_text())
    df = pd.DataFrame(js["data"] if isinstance(js, dict) else js)
    n_dup = int(df.duplicated(["startTime", "fuelType"]).sum())
    df = df.sort_values("publishTime").drop_duplicates(["startTime", "fuelType"], keep="last")
    wide = df.pivot(index="startTime", columns="fuelType", values="generation")
    h = to_hourly(wide, index)
    missing_row = h.isna().all(axis=1)
    h = h.fillna(0.0)
    h.loc[missing_row] = np.nan
    h, n = fill_short_gaps(h)
    return h, n // max(h.shape[1], 1), n_dup


def settlement_to_utc(day, period) -> pd.DatetimeIndex:
    """GB settlement period start in UTC: local midnight + (period - 1) x 30 min elapsed."""
    midnight = pd.DatetimeIndex(day).tz_localize("Europe/London").tz_convert("UTC")
    return midnight + pd.to_timedelta((np.asarray(period) - 1) * 30, unit="min")


def _neso_dates(s: pd.Series) -> pd.Series:
    """NESO writes '01-JAN-2022' in one file, '01-Apr-23' in another and '2025-01-01' since
    2025: pick the format by the length of the first and last parts (a 4-digit format would
    read '23' as year 23)."""
    s = s.astype(str).str.strip()
    iso = s.str.split("-").str[0].str.len() == 4
    four = s.str.split("-").str[-1].str.len() == 4
    out = pd.Series(pd.NaT, index=s.index, dtype="datetime64[ns]")
    out[four] = pd.to_datetime(s[four], format="%d-%b-%Y", errors="coerce")
    out[iso] = pd.to_datetime(s[iso], format="%Y-%m-%d", errors="coerce")
    two = ~four & ~iso
    out[two] = pd.to_datetime(s[two], format="%d-%b-%y", errors="coerce")
    return out


def gb_neso(year: int, index: pd.DatetimeIndex) -> pd.DataFrame:
    """NESO historic demand, hourly MW: nd, embedded_wind, embedded_solar, pumping.
    Settlement period p starts at local (Europe/London) midnight + (p - 1) x 30 min,
    counted in elapsed time, so 46/50-period clock-change days come out right."""
    # The Brussels year starts at 23:00 UTC on 31 Dec, one hour before the NESO file
    # (UK midnight): read the neighbouring years' files when present, and fill what is
    # still missing at the edges from the nearest hour (at most 2 h; 5.88).
    files = [GB_RAW / f"neso_demanddata_{y}.csv" for y in (year - 1, year, year + 1)]
    n = pd.concat([pd.read_csv(f) for f in files if f.exists()], ignore_index=True)
    day = _neso_dates(n["SETTLEMENT_DATE"])
    if day.isna().any():
        raise ValueError(f"NESO {year}: unparsed dates {n.loc[day.isna(), 'SETTLEMENT_DATE'].unique()[:5]}")
    t = settlement_to_utc(day, n["SETTLEMENT_PERIOD"])
    df = pd.DataFrame({"nd": n["ND"].to_numpy(float),
                       "embedded_wind": n["EMBEDDED_WIND_GENERATION"].to_numpy(float),
                       "embedded_solar": n["EMBEDDED_SOLAR_GENERATION"].to_numpy(float),
                       "pumping": n["PUMP_STORAGE_PUMPING"].to_numpy(float)}, index=t)
    h = fill_short_gaps(to_hourly(df, index))[0]
    return h.bfill(limit=2).ffill(limit=2)


def gb_mid_price_gbp(year: int, index: pd.DatetimeIndex) -> pd.Series:
    """Elexon MID APXMIDP price, hourly GBP/MWh (validation only; N2EXMIDP is ~all 0)."""
    m = pd.read_csv(GB_RAW / f"elexon_mid_{year}.csv")
    m = m[m["dataProvider"] == "APXMIDP"]
    s = pd.Series(m["price"].to_numpy(float), index=m["startTime"])
    return fill_short_gaps(to_hourly(s, index))[0].rename("GB_gbp")


def gb_remit(years_published=None) -> pd.DataFrame:
    """REMIT production-unavailability notices for the GB bidding zone, cleaned:
    latest revision per mrid, Dismissed dropped. One row per notice."""
    rows = []
    for f in sorted((GB_RAW / "elexon_remit").glob("remit_published_*.jsonl")):
        if years_published and int(f.stem[-7:-3]) not in years_published:
            continue
        with f.open() as fh:
            for line in fh:
                r = json.loads(line)
                if r.get("eventType") == "Production unavailability" and r.get("biddingZone") == "10YGB----------A":
                    rows.append(r)
    d = pd.DataFrame(rows)
    d = d.sort_values(["revisionNumber", "publishTime"]).drop_duplicates("mrid", keep="last")
    return d[d["eventStatus"] != "Dismissed"].reset_index(drop=True)


def gb_remit_segments(notices: pd.DataFrame) -> pd.DataFrame:
    """Expand notices into segments (unit, fuel, start, end, lost_mw): the outage profile
    if given (capacity per sub-period), else normal - available over the event."""
    out = []
    for r in notices.itertuples(index=False):
        normal = r.normalCapacity
        prof = r.outageProfile if isinstance(r.outageProfile, list) and r.outageProfile else None
        if prof:
            for p in prof:
                out.append((r.affectedUnit, r.fuelType, p["startTime"], p["endTime"], normal - p["capacity"]))
        else:
            out.append((r.affectedUnit, r.fuelType, r.eventStartTime, r.eventEndTime, normal - r.availableCapacity))
    s = pd.DataFrame(out, columns=["unit", "plant_type", "start", "end", "lost_mw"])
    s["start"], s["end"] = pd.to_datetime(s["start"], utc=True), pd.to_datetime(s["end"], utc=True)
    s["lost_mw"] = pd.to_numeric(s["lost_mw"], errors="coerce").clip(lower=0)
    s = s[s["start"] >= pd.Timestamp("2000-01-01", tz="UTC")]   # one notice is dated 1020
    return s.dropna(subset=["lost_mw", "start", "end"])


def gb_units(notices: pd.DataFrame, year: int) -> pd.DataFrame:
    """GB unit list for `year` (decision Q2 = A): every unit with at least one
    (non-dismissed, latest-revision) production notice whose event overlaps the year;
    capacity = its largest normalCapacity among those notices."""
    y0 = pd.Timestamp(f"{year}-01-01", tz="UTC")
    y1 = pd.Timestamp(f"{year + 1}-01-01", tz="UTC")
    s = pd.to_datetime(notices["eventStartTime"], utc=True)
    e = pd.to_datetime(notices["eventEndTime"], utc=True)
    n = notices[(s < y1) & (e > y0)]
    return (n.groupby("affectedUnit")
             .agg(plant_type=("fuelType", "last"), capacity_mw=("normalCapacity", "max"))
             .reset_index().rename(columns={"affectedUnit": "unit"}))
