"""
Fuel and carbon prices for the 5-zone PyPSA model (PLAN.md Phase 3 option (c), WP2/WP3).

Decisions (temp_phase3_log.md 5.68-5.81):
- Gas, one daily hub price per zone, EUR/MWh on a gross calorific (GCV) basis, per gas
  day (06:00-06:00 CET; the GB gas day 05:00-05:00 UK time is the same hours):
      DE_LU  THE VTP daily average price            (THE DataExport XML)
      FR     PEG "Prix moyen", zone TRF             (NaTran monthly XML)
      GB     System Average Price, p/kWh            (ONS xlsx) -> EUR at the ECB daily rate
      NL     TTF, EEX day index                     (Gasradar CSV)
      BE     ZTP, built in three periods (5.73, 5.75):
             - up to 7 Dec 2022: Gasradar TTF + EEX ZTP-TTF last-price spread by delivery
               day (Energy Map file); 20 Jan-28 Feb 2022 monthly spread from Elexys;
               forward fill of at most 3 days;
             - 8 Dec 2022 - 23 Jan 2023: archived official EEX EGSI ZTP (Wayback), or,
               without that file, its stand-in rebuilt from the Energy Map file
               (rebuild_egsi_day);
             - from 24 Jan 2023: EEX ZTP end_of_day_index, trading day -> delivery day.
  GCV -> NCV: x 1/0.9 on the price (IEA: NCV = 0.9 x GCV for natural gas; PyPSA-Eur
  GAS_NCV_PER_GCV = 0.9), because efficiencies (DIW) and fuel factors (IPCC) are NCV-based.
- Coal: World Bank Pink Sheet "Coal, South African" (FOB Richards Bay, 6,000 kcal/kg NAR),
  monthly USD/t -> EUR at the ECB monthly rate, / 6.978 MWh/t; no freight (user, 17 Nov).
- Oil: World Bank "Crude oil, Brent" USD/bbl, / 1.603 MWh/bbl (IPCC crude NCV 42.3 GJ/t,
  7.33 bbl/t).
- Lignite 3.10, uranium 3.00 EUR/MWh_th constant (DIW DD92 Table 7; user, 15 Nov).
- Carbon: EU = EEX daily EUA auction price, each held until the next auction; 1-9 Jan
  2022 (before the first 2022 auction) back-filled with the 10 Jan price. GB = UK ETS
  auction clearing price held until the next auction (main) or the official monthly
  average of the December UKA futures (sensitivity), plus Carbon Price Support at HMRC's
  per-fuel rates, GBP -> EUR at the ECB daily rate.

All prices are mapped onto the model's hourly UTC index by the Brussels local date (gas:
by gas day). Nothing here downloads; raw files come from scripts/download_*.py, and the
readers take the newest file of each source.

Days and months that a source does not cover take a substitute, noted for the results
(data_notes.py):
- gas: a hub without a price takes the TTF of the same day (ZTP before 15 Dec 2020, PEG
  before Nov 2018, THE before Oct 2021, any hub after its last day); TTF keeps its last price
  after its last day, and its first price (2 Jan 2018) up to 7 days before it;
- coal, oil, exchange rates and the EU carbon price: the last value;
- UK carbon price after the last auction in the reports: the monthly average of the Cost
  Containment Mechanism, then its last value; before the first UK auction (19 May 2021): the
  EU auction price in GBP (GB was in the EU ETS until 2020).
There is no TTF price before 2018, so no year before 2018 can be built.
"""
from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import data_notes as notes

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
GAS = RAW / "gas"
PRICES = DATA / "prices"

TZ = "Europe/Brussels"

# ---------------------------------------------------------------- constants (sourced)
GAS_NCV_PER_GCV = 0.9            # IEA Key World Energy Statistics methodology; PyPSA-Eur
COAL_NCV_PER_GCV = 0.95          # IEA convention (5 % for coal), only for the CPS coal rate
COAL_MWH_PER_T = 6000 * 4.1868 / 3600   # 6,000 kcal/kg NAR (World Bank SA spec) = 6.978
OIL_MWH_PER_BBL = 42.3 / 7.33 / 3.6     # IPCC crude NCV 42.3 GJ/t, 7.33 bbl/t = 1.603
LIGNITE_EUR_PER_MWH = 3.10       # DIW DD92 Table 7
URANIUM_EUR_PER_MWH = 3.00       # DIW DD92 Table 7
# Carbon Price Support (GB only), HMT Budget 2021 OOTLAR Annex A / HMRC CCL rates,
# 1 Apr 2016 - 31 Mar 2028, "carbon price equivalent 18.00" GBP/t CO2.
CPS_GAS_GBP_PER_KWH_GCV = 0.00331
CPS_COAL_GBP_PER_GJ_GROSS = 1.54790
CPS_GBP_PER_T = 18.0             # applied with the IPCC factor for oil
IPCC_T_CO2_PER_MWH = {           # IPCC 2006 Vol. 2 Ch. 2 Table 2.2, kg/TJ NCV x 3.6e-6
    "gas": 56_100 * 3.6e-6,
    "hard_coal": 94_600 * 3.6e-6,
    "lignite": 101_000 * 3.6e-6,
    "oil": 74_100 * 3.6e-6,      # gas/diesel oil
    "nuclear": 0.0,
}
TTF_NAME = "Dutch gas price (TTF, Gasradar)"
OTHER_HUBS = {"BE": "Belgian gas price (ZTP)", "FR": "French gas price (PEG, NaTran)",
              "DE_LU": "German gas price (THE)", "GB": "British gas price (SAP, ONS)"}
WORLD_BANK_NAMES = {"coal_sa": "South African coal price (World Bank)",
                    "coal_au": "Australian coal price (World Bank)",
                    "brent": "Brent oil price (World Bank)"}
DAYS_BEFORE_FIRST_TTF = 7
# The model needs a price for every day of the year, but these sources do not publish every day.
# The limits say how many days without a new price are normal at the end of the year:
# up to the limit, the last price is kept without a warning; beyond it, prices are missing
# and a warning is given. Example for the EU auctions (limit of 21 days):
#   last price on 15 December: 16 days without a price until 31 December, normal;
#   last price on 1 December: 30 days without a price until 31 December, warning.
FIXING_GAP_DAYS = 4        # ECB exchange rates: none on weekends and holidays
EU_AUCTION_GAP_DAYS = 21   # EU auctions: none after mid-December (last one on 14 to 20 December)
UK_AUCTION_GAP_DAYS = 28   # UK auctions: every 2 weeks, 4 weeks around New Year

ZTP_SWITCH = pd.Timestamp("2022-12-12")   # Energy Map date convention changes here (5.73)
ZTP_GAP = (pd.Timestamp("2022-01-20"), pd.Timestamp("2022-02-28"))
ZTP_WAYBACK = (pd.Timestamp("2022-12-08"), pd.Timestamp("2023-01-23"))
EGSI_WAYBACK = GAS / "eex_egsi_day_45days_wayback_20230123.csv"
EGSI_REBUILT = GAS / "eex_egsi_day_rebuilt_from_energymap.csv"   # stand-in for EGSI_WAYBACK
DA, WE = "день наперед", "вихідні"       # Energy Map commodity_type: day-ahead, weekend


# ---------------------------------------------------------------- helpers
def hourly_index(year: int) -> pd.DatetimeIndex:
    """Hour-beginning UTC timestamps of the Brussels calendar year (8,760)."""
    return pd.date_range(pd.Timestamp(f"{year}-01-01", tz=TZ), pd.Timestamp(f"{year + 1}-01-01", tz=TZ),
                         freq="1h", inclusive="left").tz_convert("UTC")


def gas_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """Gas day (naive date) of each UTC hour: 06:00-06:00 Brussels time."""
    return (index.tz_convert(TZ) - pd.Timedelta(hours=6)).tz_localize(None).normalize()


def local_day(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    return index.tz_convert(TZ).tz_localize(None).normalize()


def daily_to_hourly(daily: pd.Series, index: pd.DatetimeIndex, by_gas_day: bool, what: str) -> pd.Series:
    """Map a daily series (naive date index) onto hourly UTC timestamps; raises if any
    needed day is missing."""
    days = gas_day(index) if by_gas_day else local_day(index)
    vals = daily.reindex(days).to_numpy()
    if np.isnan(vals).any():
        missing = sorted(set(days[np.isnan(vals)].date))
        raise ValueError(f"{what}: no value for {len(missing)} day(s), e.g. {missing[:5]}")
    return pd.Series(vals, index=index, name=what)


def monthly_to_hourly(monthly: pd.Series, index: pd.DatetimeIndex, what: str) -> pd.Series:
    months = index.tz_convert(TZ).tz_localize(None).to_period("M")
    vals = monthly.reindex(months).to_numpy(dtype=float)
    if np.isnan(vals).any():
        raise ValueError(f"{what}: no value for month(s) {sorted(set(months[np.isnan(vals)].astype(str)))}")
    return pd.Series(vals, index=index, name=what)


# ---------------------------------------------------------------- files
def latest_file(folder: Path, pattern: str) -> Path:
    """The last file matching `pattern` by name (dated names: the newest release)."""
    files = sorted(folder.glob(pattern))
    if len(files) == 0:
        raise FileNotFoundError(f"no file {folder / pattern}")
    return files[-1]


def all_csv(folder: Path, pattern: str, date_column: str) -> pd.DataFrame:
    """All CSV files matching `pattern`, stacked; a date in several files keeps the row of
    the file that comes last by name."""
    files = sorted(folder.glob(pattern))
    if len(files) == 0:
        raise FileNotFoundError(f"no file {folder / pattern}")
    tables = [pd.read_csv(f, parse_dates=[date_column]) for f in files]
    table = pd.concat(tables).drop_duplicates(subset=date_column, keep="last")
    return table.sort_values(date_column)


def this_december() -> pd.Period:
    """The month up to which monthly prices are extended."""
    return pd.Period(f"{pd.Timestamp.now().year}-12", "M")


def step_daily(points: pd.Series, start: str, end: str, backfill_days: int = 0) -> pd.Series:
    """Event prices (e.g. auctions) held until the next event, on every calendar day
    start..end. Days before the first event are back-filled only within backfill_days."""
    days = pd.date_range(start, end, freq="D")
    s = points.sort_index()
    s = s[~s.index.duplicated(keep="last")]
    out = s.reindex(days.union(s.index)).ffill().reindex(days)
    if backfill_days:
        out = out.bfill(limit=backfill_days)
    return out


def read_xlsx_sheet(path: Path, sheet: str) -> list[dict[str, str]]:
    """Rows of one worksheet as {column letter: text} (stdlib only; the env has no openpyxl)."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    rel_ns = "{http://schemas.openxmlformats.org/package/2006/relationships}"
    with zipfile.ZipFile(path) as z:
        strings = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", ns):
                strings.append("".join(t.text or "" for t in si.iter(f"{{{ns['m']}}}t")))
        wb = ET.fromstring(z.read("xl/workbook.xml"))
        rid = None
        for s in wb.find("m:sheets", ns):
            if s.get("name") == sheet:
                rid = s.get(f"{{{ns['r']}}}id")
        if rid is None:
            raise ValueError(f"{path.name}: no sheet {sheet!r}")
        rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        target = next(r.get("Target") for r in rels.iter(f"{rel_ns}Relationship") if r.get("Id") == rid)
        target = target.lstrip("/")
        target = target if target.startswith("xl/") else "xl/" + target
        rows = []
        for r in ET.fromstring(z.read(target)).iter(f"{{{ns['m']}}}row"):
            row = {}
            for c in r.findall("m:c", ns):
                v = c.find("m:v", ns)
                if v is None:
                    text = c.findtext(".//m:t", namespaces=ns)
                elif c.get("t") == "s":
                    text = strings[int(v.text)]
                else:
                    text = v.text
                row[re.sub(r"\d", "", c.get("r"))] = text
            rows.append(row)
    return rows


# ---------------------------------------------------------------- FX
def _ecb(path: Path) -> pd.Series:
    e = pd.read_csv(path, usecols=["TIME_PERIOD", "OBS_VALUE"])
    return e.set_index("TIME_PERIOD")["OBS_VALUE"].astype(float)


def gbp_per_eur_daily(start: str, end: str, path: Path | None = None) -> pd.Series:
    """ECB reference rate GBP per EUR on every calendar day (weekends/holidays: last fixing)."""
    if path is None:
        path = latest_file(RAW, "ecb_exr_gbp_per_eur_daily*.csv")
    s = _ecb(path)
    s.index = pd.to_datetime(s.index)
    out = step_daily(s, start, end)
    note_held(out, s.index.max(), FIXING_GAP_DAYS, "GBP exchange rate (ECB)", "fixing")
    return out


def note_held(daily: pd.Series, last: pd.Timestamp, normal_gap_days: int, what: str, event: str) -> None:
    """Note the days after the last event of a step_daily series, once they exceed the
    normal pause between two events."""
    if daily.index.max() > last + pd.Timedelta(days=normal_gap_days):
        notes.note_gap(what, daily.index[daily.index > last], f"the last {event}, of {last:%d %b %Y}")


def usd_per_eur_monthly(path: Path | None = None) -> pd.Series:
    """ECB reference rate USD per EUR, monthly average."""
    if path is None:
        path = latest_file(RAW, "ecb_exr_usd_per_eur_monthly*.csv")
    s = _ecb(path)
    s.index = pd.PeriodIndex(s.index, freq="M")
    return notes.hold_last_month(s, "USD exchange rate (ECB)", this_december())


# ---------------------------------------------------------------- gas, one hub per zone (EUR/MWh GCV, daily)
def gas_the(years) -> pd.Series:
    """THE VTP daily average price; years without a file (before 2021) stay empty."""
    parts = []
    for y in years:
        path = GAS / f"the_prices_energy_imbalance_{y}.xml"
        if not path.exists():
            continue
        root = ET.parse(path).getroot()
        for e in root:
            if e.findtext("Unit") != "EUR/MWh":
                raise ValueError(f"THE {y}: unit {e.findtext('Unit')!r}")
            parts.append((pd.Timestamp(e.findtext("Gasday")[:10]), float(e.findtext("VTPDailyAveragePrice"))))
    s = pd.Series(dict(parts), dtype=float).sort_index()
    return s.rename("DE_LU")


def gas_peg(directory: Path = GAS / "natran_peg_trf") -> pd.Series:
    out = {}
    for f in sorted(directory.glob("TRF_*.xml")):
        root = ET.parse(f).getroot()
        labels = [c.get("label") for c in root.iter("category")]
        ds = [d for d in root.iter("dataset") if d.get("seriesName") == "Prix moyen"]
        if len(ds) != 1:
            raise ValueError(f"{f.name}: expected one 'Prix moyen' dataset")
        vals = [s.get("value") for s in ds[0].iter("set")]
        if len(vals) != len(labels):
            raise ValueError(f"{f.name}: {len(labels)} days but {len(vals)} values")
        for lab, v in zip(labels, vals):
            if v not in (None, ""):
                out[pd.to_datetime(lab, format="%d-%m-%Y")] = float(v)
    return pd.Series(out).sort_index().rename("FR")


def gas_sap_gbp(path: Path | None = None) -> pd.Series:
    """ONS daily SAP, GBP/MWh (GCV); the sheet holds p/kWh with Excel serial dates."""
    if path is None:
        path = latest_file(GAS, "ons_sap_*_edition.xlsx")
    try:
        rows = read_xlsx_sheet(path, "Table 1 Daily SAP of Gas")
    except ValueError:
        rows = read_xlsx_sheet(path, "1.Daily SAP Gas")   # name since the 2025 edition
    hdr = next(i for i, r in enumerate(rows) if r.get("A") == "Date")
    if rows[hdr].get("B") != "SAP actual day":
        raise ValueError(f"unexpected ONS header {rows[hdr]}")
    out = {}
    for r in rows[hdr + 1:]:
        try:
            d = pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(float(r["A"])))
            out[d] = float(r["B"]) * 10.0      # p/kWh -> GBP/MWh
        except (KeyError, TypeError, ValueError):
            continue
    return pd.Series(out).sort_index().rename("GB_gbp")


def gas_ttf(path: Path | None = None) -> pd.Series:
    if path is None:
        path = latest_file(GAS, "gasradar_gasprijs_per_dag*.csv")
    g = pd.read_csv(path)
    return pd.Series(g["eur_per_mwh"].to_numpy(float), index=pd.to_datetime(g["gasdag"])).rename("NL")


def elexys_monthly(path: Path = GAS / "elexys_eex_ztp_gas_spot.html") -> pd.Series:
    """Monthly EEX ZTP spot averages embedded in the Elexys page (validation / gap fill)."""
    html = path.read_text(encoding="utf-8", errors="replace")
    pairs = re.findall(r'"value":"([\d.]+)","label":"([A-Z][a-z]{2} \d{4})"', html)
    if not pairs:
        raise ValueError("no monthly values found in the Elexys page")
    s = pd.Series({pd.Period(pd.to_datetime(lab, format="%b %Y"), "M"): float(v) for v, lab in pairs})
    return s.sort_index()


def read_energymap(path: Path | None = None) -> pd.DataFrame:
    """The ZTP and TTF rows of the Energy Map EEX file (default: the newest one)."""
    if path is None:
        files = sorted(RAW.glob("energymap_eex_gas_hub_spot_*.csv"))
        if len(files) == 0:
            raise FileNotFoundError("no data/raw/energymap_eex_gas_hub_spot_*.csv: "
                                    "run scripts/download_carbon_and_energymap.py --energymap")
        path = files[-1]
    em = pd.read_csv(path)
    em["date"] = pd.to_datetime(em["date"])
    return em[em.hub_name.isin(["ZTP", "TTF"])]


def _ztp_spread_by_delivery(em: pd.DataFrame) -> pd.Series:
    """ZTP-TTF last-price spread per delivery day from the Energy Map EEX file (5.73):
    before 12 Dec 2022 the date is the delivery day; from then on it is the trading day
    (day-ahead -> next business day, weekend product -> Sat and Sun)."""
    rows = []
    for d, ct, hub, p in em[["date", "commodity_type", "hub_name", "last_price"]].itertuples(index=False):
        if d < ZTP_SWITCH:
            deliv = [d]
        elif ct == DA:
            deliv = [d + pd.offsets.BDay(1)]
        elif ct == WE:
            sat = d + pd.offsets.Week(weekday=5)
            deliv = [sat, sat + pd.Timedelta(days=1)]
        else:  # Christmas / Boxing Day products, dated by delivery
            deliv = [d]
        rows += [(x, ct, hub, p) for x in deliv]
    df = pd.DataFrame(rows, columns=["deliv", "ct", "hub", "p"])
    piv = df.pivot_table(index=["deliv", "ct"], columns="hub", values="p")
    return (piv["ZTP"] - piv["TTF"]).dropna().groupby(level=0).mean()


def _ztp_eod_by_delivery(em: pd.DataFrame) -> pd.Series:
    """EEX ZTP end_of_day_index (= EGSI ZTP) per delivery day; trading day -> delivery
    as in _ztp_spread_by_delivery (only exists from 12 Dec 2022)."""
    z = em[(em.hub_name == "ZTP") & em.end_of_day_index.notna()]
    rows = []
    for d, ct, v in z[["date", "commodity_type", "end_of_day_index"]].itertuples(index=False):
        if ct == DA:
            deliv = [d + pd.offsets.BDay(1)]
        elif ct == WE:
            sat = d + pd.offsets.Week(weekday=5)
            deliv = [sat, sat + pd.Timedelta(days=1)]
        else:
            deliv = [d]
        rows += [(x, v) for x in deliv]
    return pd.DataFrame(rows, columns=["d", "v"]).groupby("d")["v"].mean()


def rebuild_egsi_day(em: pd.DataFrame, ttf: pd.Series) -> pd.DataFrame:
    """Stand-in for the archived EGSI Day file (EGSI_WAYBACK): the ZTP price of each delivery
    day of ZTP_WAYBACK, with its columns (Delivery Day, Hub, Value) plus Source.

    A day takes the EEX ZTP end_of_day_index (= EGSI ZTP) when the Energy Map file has one
    ("eex_eod_index"); otherwise the TTF index plus the ZTP-TTF last-price spread,
    interpolated in time between the nearest delivery days that have a spread
    ("ttf_plus_interpolated_spread").

    Error of the second rule, tested by hiding 4 days in a row that have the index: median
    0.4 EUR/MWh and 95th percentile 14 on 24 Jan 2023 - 2025 (0.8 and 14 when the price itself
    is interpolated); median 3.8 on 13 Dec 2022 - 23 Jan 2023, the nearest days (2.6 when the
    price itself is interpolated)."""
    days = pd.date_range(ZTP_WAYBACK[0], ZTP_WAYBACK[1], freq="D")
    eod = _ztp_eod_by_delivery(em).reindex(days)
    margin = pd.Timedelta(days=14)
    around = pd.date_range(ZTP_WAYBACK[0] - margin, ZTP_WAYBACK[1] + margin, freq="D")
    spread_around = _ztp_spread_by_delivery(em).reindex(around)
    spread = spread_around.interpolate(method="time", limit_area="inside").reindex(days)
    ttf = ttf.reindex(days)
    rows = []
    for day in days:
        if pd.notna(eod[day]):
            value = eod[day]
            source = "eex_eod_index"
        else:
            value = ttf[day] + spread[day]
            source = "ttf_plus_interpolated_spread"
        if pd.isna(value):
            raise ValueError(f"no ZTP price can be rebuilt for {day:%d %b %Y}")
        rows.append({"Delivery Day": f"{day:%Y-%m-%d}", "Hub": "ZTP",
                     "Value": round(float(value), 3), "Source": source})
    return pd.DataFrame(rows)


def gas_ztp(start: str, end: str,
            energymap: Path | None = None,
            wayback: Path = EGSI_WAYBACK) -> tuple[pd.Series, pd.Series]:
    """BE gas price (EUR/MWh GCV) per delivery day start..end, and the source of each day
    ("reconstruction", "elexys_gap_fill", "ffill", "egsi_wayback", "eex_eod_index", and
    "ttf_plus_interpolated_spread" in the stand-in of the archived file)."""
    em = read_energymap(energymap)
    days = pd.date_range(start, end, freq="D")
    ttf = gas_ttf().reindex(days)
    src = pd.Series("", index=days, dtype=object)

    # period 1: reconstruction (to 7 Dec 2022)
    spread = _ztp_spread_by_delivery(em).reindex(days)
    spread_raw = spread.copy()
    src[spread.notna()] = "reconstruction"
    gap = (days >= ZTP_GAP[0]) & (days <= ZTP_GAP[1])
    elexys = elexys_monthly()
    month_ttf = ttf.groupby(days.to_period("M")).mean()
    monthly_spread = (elexys - month_ttf.reindex(elexys.index))
    fill = pd.Series(days.to_period("M").map(monthly_spread), index=days)
    use_fill = gap & spread.isna()
    spread[use_fill] = fill[use_fill]
    src[use_fill] = "elexys_gap_fill"
    before = spread.notna()
    spread = spread.ffill(limit=3)
    src[spread.notna() & ~before] = "ffill"
    ztp = ttf + spread

    # period 2: archived official EGSI ZTP, or its stand-in (column Source labels each day)
    if not wayback.exists():
        wayback = EGSI_REBUILT
    if not wayback.exists():
        raise FileNotFoundError(f"no {wayback}: run scripts/download_carbon_and_energymap.py")
    wb = pd.read_csv(wayback, sep=";")
    wb["d"] = pd.to_datetime(wb["Delivery Day"], errors="coerce")
    wb = wb.dropna(subset=["d"])
    egsi_rows = wb[wb["Hub"].str.strip() == "ZTP"].set_index("d")
    egsi = egsi_rows["Value"].astype(float)
    p2 = (days >= ZTP_WAYBACK[0]) & (days <= ZTP_WAYBACK[1])
    ztp[p2] = egsi.reindex(days[p2]).to_numpy()
    if "Source" in egsi_rows.columns:
        src[p2] = egsi_rows["Source"].reindex(days[p2]).to_numpy()
    else:
        src[p2] = "egsi_wayback"

    # period 3: EEX end-of-day index; where the file has no index for a delivery day
    # (e.g. trading days 11-12 May 2023), the period-1 method (TTF index + same-day
    # ZTP-TTF last-price spread) fills it (5.83); forward fill (<= 3 days) only after that
    p3 = days > ZTP_WAYBACK[1]
    eod = _ztp_eod_by_delivery(em).reindex(days[p3])
    n_obs = eod.notna().to_numpy()
    fallback = (ttf + spread_raw).reindex(days[p3])
    eod = eod.fillna(fallback)
    n_fb = eod.notna().to_numpy() & ~n_obs
    eod = eod.ffill(limit=3)
    ztp[p3] = eod.to_numpy()
    src[p3] = np.where(n_obs, "eex_eod_index", np.where(n_fb, "reconstruction_fallback",
                                                        np.where(eod.notna().to_numpy(), "ffill", "")))
    src[ztp.isna()] = "missing"
    return ztp.rename("BE"), src


def daily_gas_eur_gcv(years, be: str = "ztp") -> tuple[pd.DataFrame, pd.Series]:
    """Daily gas price per zone, EUR/MWh GCV, gas days 31 Dec (first year - 1) .. 31 Dec
    (last year). be = "ztp" (main) or "ttf" (sensitivity, BE = TTF). Returns (prices,
    BE source labels)."""
    if be not in ("ztp", "ttf"):
        raise ValueError(f"be must be 'ztp' or 'ttf', got {be!r}")
    start, end = f"{min(years) - 1}-12-31", f"{max(years)}-12-31"
    days = pd.date_range(start, end, freq="D")
    fx = gbp_per_eur_daily(start, end)
    gb = gas_sap_gbp().reindex(days) / fx
    ztp, src = gas_ztp(start, end)
    df = pd.DataFrame({"BE": ztp if be == "ztp" else gas_ttf().reindex(days),
                       "FR": gas_peg().reindex(days), "NL": gas_ttf().reindex(days),
                       "DE_LU": gas_the(years).reindex(days), "GB": gb.to_numpy()}, index=days)
    df["NL"] = notes.hold_last(df["NL"], TTF_NAME)
    df["NL"] = notes.hold_first(df["NL"], TTF_NAME, DAYS_BEFORE_FIRST_TTF)
    if be == "ttf":
        df["BE"] = df["NL"]
    src[df["BE"].isna() & df["NL"].notna()] = "ttf_substitute"
    for zone, what in OTHER_HUBS.items():
        df[zone] = notes.fill_from(df[zone], df["NL"], what, "the Dutch TTF price of the same day")
    return df, src


# ---------------------------------------------------------------- coal, oil (monthly)
def worldbank_monthly(path: Path | None = None) -> pd.DataFrame:
    """World Bank Pink Sheet monthly: coal_sa, coal_au (USD/t), brent (USD/bbl)."""
    if path is None:
        path = latest_file(RAW, "worldbank_cmo_historical_data_monthly*.xlsx")
    rows = read_xlsx_sheet(path, "Monthly Prices")
    hdr = next(r for r in rows if (r.get("B") or "").startswith("Crude oil"))
    want = {"Coal, South African": "coal_sa", "Coal, Australian": "coal_au", "Crude oil, Brent": "brent"}
    cols = {}
    for col, name in hdr.items():
        for k, v in want.items():
            if name and name.strip().rstrip("*").strip() == k:
                cols[v] = col
    if len(cols) != len(want):
        raise ValueError(f"World Bank columns not found: {set(want.values()) - set(cols)}")
    out = {}
    for r in rows:
        m = re.fullmatch(r"(\d{4})M(\d{2})", r.get("A") or "")
        if m:
            out[pd.Period(f"{m[1]}-{m[2]}", "M")] = {k: pd.to_numeric(r.get(c), errors="coerce")
                                                     for k, c in cols.items()}
    prices = pd.DataFrame.from_dict(out, orient="index").sort_index()
    held = {}
    for name, what in WORLD_BANK_NAMES.items():
        held[name] = notes.hold_last_month(prices[name], what, this_december())
    return pd.DataFrame(held)


def coal_oil_eur_per_mwh_monthly() -> pd.DataFrame:
    wb = worldbank_monthly()
    usd = usd_per_eur_monthly()
    eur = wb.div(usd.reindex(wb.index), axis=0)
    return pd.DataFrame({"hard_coal": eur["coal_sa"] / COAL_MWH_PER_T,
                         "hard_coal_au": eur["coal_au"] / COAL_MWH_PER_T,
                         "oil": eur["brent"] / OIL_MWH_PER_BBL}).dropna()


# ---------------------------------------------------------------- carbon (EUR/t, daily)
def eua_daily(start: str, end: str) -> pd.Series:
    """EU auction price, EUR/t, held until the next auction."""
    e = all_csv(PRICES, "eex_eua_auction_daily_*.csv", "date").set_index("date")["eua_auction_price_eur_per_t"]
    out = step_daily(e, start, end)
    note_held(out, e.index.max(), EU_AUCTION_GAP_DAYS, "EU carbon price (EEX auctions)", "auction price")
    return out


def _ccm_daily(days: pd.DatetimeIndex) -> pd.Series:
    """Monthly average UK allowance price of the Cost Containment Mechanism, GBP/t, per day."""
    m = all_csv(PRICES, "uk_ets_ccm_monthly_avg_*.csv", "month")
    s = pd.Series(m["ccm_monthly_avg_gbp_per_t"].to_numpy(float), index=pd.PeriodIndex(m["month"], freq="M"))
    return pd.Series(days.to_period("M").map(s).to_numpy(float), index=days)


def uka_gbp_daily(start: str, end: str, variant: str = "auction") -> pd.Series:
    """UK ETS price, GBP/t: "auction" (main, step) or "ccm_monthly" (sensitivity)."""
    days = pd.date_range(start, end, freq="D")
    if variant == "auction":
        a = all_csv(PRICES, "uk_ets_auctions_*.csv", "auction_date").set_index("auction_date")
        out = step_daily(a["clearing_price_gbp_per_t"], start, end)
        if days.max() > a.index.max() + pd.Timedelta(days=UK_AUCTION_GAP_DAYS):
            out[days > a.index.max()] = np.nan
            out = notes.fill_from(out, _ccm_daily(days), "UK carbon auction price (UK ETS Authority reports)",
                                  "the monthly average UK allowance price of the Cost Containment Mechanism")
    elif variant == "ccm_monthly":
        out = _ccm_daily(days)
    else:
        raise ValueError(f"variant must be 'auction' or 'ccm_monthly', got {variant!r}")
    out = notes.hold_last(out, "UK carbon price (UK ETS)")
    eu_in_gbp = eua_daily(start, end) * gbp_per_eur_daily(start, end)
    return notes.fill_from(out, eu_in_gbp, "UK ETS carbon price (first UK auction on 19 May 2021)",
                           "the EU auction price in GBP (GB was in the EU ETS until 2020)")


def cps_gbp_per_mwh_th() -> dict[str, float]:
    """Carbon Price Support per MWh of fuel (NCV), GBP, at HMRC's statutory rates."""
    return {"gas": CPS_GAS_GBP_PER_KWH_GCV * 1000 / GAS_NCV_PER_GCV,
            "hard_coal": CPS_COAL_GBP_PER_GJ_GROSS * 3.6 / COAL_NCV_PER_GCV,
            "oil": CPS_GBP_PER_T * IPCC_T_CO2_PER_MWH["oil"],
            "lignite": CPS_GBP_PER_T * IPCC_T_CO2_PER_MWH["lignite"],
            "nuclear": 0.0}


# ---------------------------------------------------------------- hourly table for the model
def hourly_prices(year: int, be_gas: str = "ztp", uk_carbon: str = "auction") -> pd.DataFrame:
    """Hourly UTC table for one year:
    gas_{zone} EUR/MWh_th NCV; hard_coal, oil, lignite, uranium EUR/MWh_th NCV;
    co2_eu, co2_gb EUR/t; cps_{fuel} EUR/MWh_th (GB only); fx_gbp_per_eur."""
    idx = hourly_index(year)
    start, end = f"{year - 1}-12-31", f"{year}-12-31"
    gas, _ = daily_gas_eur_gcv([year], be=be_gas)
    out = {f"gas_{z}": daily_to_hourly(gas[z] / GAS_NCV_PER_GCV, idx, True, f"gas {z}") for z in gas}
    co = coal_oil_eur_per_mwh_monthly()
    out["hard_coal"] = monthly_to_hourly(co["hard_coal"], idx, "coal")
    out["oil"] = monthly_to_hourly(co["oil"], idx, "oil")
    out["lignite"] = pd.Series(LIGNITE_EUR_PER_MWH, index=idx)
    out["uranium"] = pd.Series(URANIUM_EUR_PER_MWH, index=idx)
    fx = daily_to_hourly(gbp_per_eur_daily(start, end), idx, False, "GBP/EUR")
    out["fx_gbp_per_eur"] = fx
    out["co2_eu"] = daily_to_hourly(eua_daily(start, end), idx, False, "EUA")
    out["co2_gb"] = daily_to_hourly(uka_gbp_daily(start, end, uk_carbon), idx, False, "UKA") / fx
    for fuel, gbp in cps_gbp_per_mwh_th().items():
        out[f"cps_{fuel}"] = gbp / fx
    return pd.DataFrame(out)
