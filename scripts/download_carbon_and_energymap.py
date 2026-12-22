"""Download or rebuild the five price files that were made by hand.

    python scripts/download_carbon_and_energymap.py
    ENERGYMAP_TOKEN=<key> python scripts/download_carbon_and_energymap.py --energymap

Run it after download_fuel_carbon.py and download_gas_prices.py: it reads their files.

Builds three files of data/prices/ from public sources (no account needed):

- eex_eua_auction_daily_2022_2023.csv: every successful auction of general allowances
  (contract T3PA: EU, Germany, Poland, Northern Ireland) in the EEX "Emission Spot Primary
  Market Auction Report". Auctions of aviation allowances (contract EAA3) are left out.
  The archive of yearly reports is linked from EEX_PAGE; EEX renames it each January
  (2012-2025, 2012-2026, ...), so its current address is read from that page.
- uk_ets_auctions_2021_2023.csv: the tables "Auction date, Clearing price" of the UK ETS
  Authority reports "Functioning of the UK carbon market" (2021-22 and 2023), the PDFs that
  scripts/download_fuel_carbon.py saves. Needs pdftotext (poppler-utils).
- uk_ets_ccm_monthly_avg_2021_2023.csv: the monthly average prices of the Cost Containment
  Mechanism, from the gov.uk page "CCM trigger prices and average monthly prices: full
  tables" (every month from May 2021).

With --energymap, also downloads data/raw/energymap_eex_gas_hub_spot_<date>.csv from the
Energy Map API (energy-map.info, dataset "Prices at European gas hubs (spot market)").
The API key is read from the environment variable ENERGYMAP_TOKEN. The API allows 10
calls per month, so this makes exactly one call, never retries, refuses a second call on
the same day, and writes every call to data/raw/energymap_calls.log. The API serves only
the Ukrainian file (product names "день наперед", "вихідні"), which is the one
price_signals/fuel_prices.py reads. The file the API serves can be older than the one on
the website (on 16 Dec 2026 the API served the file of 1 Jul 2026).

Last, rebuilds data/raw/gas/eex_egsi_day_rebuilt_from_energymap.csv, the Belgian gas price
of 8 Dec 2022 - 23 Jan 2023, from the Energy Map and TTF files (fuel_prices.rebuild_egsi_day).
It stands in for the archived EEX file eex_egsi_day_45days_wayback_20230123.csv, which the
Internet Archive no longer serves; when the archived file is there, nothing is rebuilt.

Existing files are skipped (delete a file to rebuild it), raw downloads are recorded in
data/raw/MANIFEST.jsonl, failures are listed at the end (exit 1).
"""

import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import datetime
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import download_fuel_carbon as carbon  # noqa: E402
from _download_utils import HEADERS, Failures, fetch, get, record, save_df_atomic, write_atomic  # noqa: E402
from price_signals import fuel_prices as fp  # noqa: E402

RAW = Path("data/raw")
PRICES = Path("data/prices")

EEX_SITE = "https://www.eex.com"
EEX_PAGE = EEX_SITE + "/en/markets/environmental-markets/eu-ets-auctions"
EEX_ARCHIVE_LINK = re.compile(
    r"/fileadmin/[^\"' ]*/emission-spot-primary-market-auction-report-2012-\d{4}-data\.zip")
EU_YEARS = [2022, 2023]

UK_YEARS = {2021: 16, 2022: 25, 2023: 25}  # auctions listed in the reports per year
WEDNESDAY = 2
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

CCM_PAGE = ("https://www.gov.uk/api/content/government/publications/"
            "taking-part-in-the-uk-emissions-trading-scheme-markets/"
            "cost-containment-mechanism-ccm-trigger-prices-and-average-monthly-prices-full-table")
CCM_FIRST_MONTH = "2021-05"
CCM_LAST_MONTH = "2023-12"

ENERGYMAP_DATASET = "c1dfec2a-5ee2-47fb-871e-d3455254bcc2"
ENERGYMAP_URL = f"https://energy-map.info/api/v1/resources/{ENERGYMAP_DATASET}/download/"
ENERGYMAP_LOG = RAW / "energymap_calls.log"


# ---------------------------------------------------------------- EU auctions (EEX)
def eex_archive_url():
    page = get(EEX_PAGE).text
    links = sorted(set(EEX_ARCHIVE_LINK.findall(page)))
    if len(links) != 1:
        raise ValueError(f"expected one archive link on {EEX_PAGE}, found {links}")
    return EEX_SITE + links[0]


def eu_auctions():
    out = PRICES / "eex_eua_auction_daily_2022_2023.csv"
    if out.exists():
        print(f"skip {out} (exists; delete it to rebuild)")
        return
    url = eex_archive_url()
    archive = fetch(url, RAW / "carbon" / Path(url).name, check=carbon.magic(b"PK", "zip"),
                    note="EEX Emission Spot Primary Market Auction Report, yearly archive")
    rows = []
    for year in EU_YEARS:
        report = RAW / "carbon" / f"eex_auction_report_{year}.xlsx"
        with zipfile.ZipFile(archive) as z:
            name = None
            for member in z.namelist():
                if member.endswith(f"report-{year}-data.xlsx"):
                    name = member
            if name is None:
                raise ValueError(f"no report of {year} in {archive}")
            write_atomic(report, z.read(name))
        sheet = fp.read_xlsx_sheet(report, "Primary Market Auction")
        header = None
        for number, row in enumerate(sheet):
            if row.get("B") == "Date":
                header = number
        if header is None or sheet[header].get("G") != "Auction Price €/tCO2":
            raise ValueError(f"{report.name}: header row not found")
        for row in sheet[header + 1:]:
            if row.get("E") != "T3PA" or row.get("F") != "successful":
                continue
            day = pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(float(row["B"])))
            rows.append({"date": day, "eua_auction_price_eur_per_t": float(row["G"])})
    table = pd.DataFrame(rows).sort_values("date")
    if table["date"].duplicated().any():
        raise ValueError("two auctions of general allowances on one day")
    save_df_atomic(out, table, index=False, date_format="%Y-%m-%d")
    print(f"saved {out}: {len(table)} auctions, {table['date'].min():%d %b %Y} "
          f"to {table['date'].max():%d %b %Y}")


# ---------------------------------------------------------------- UK auctions (reports)
def uk_auctions_of(lines, year):
    """Rows such as '19 May   6,052,000   £43.99   £266,227,480' of the table of one year."""
    a_row = re.compile(r"\s*(\d{1,2})[ -]([A-Za-z]{3})[a-z]*\s+[\d,]+\s+£(\d+\.\d\d)\s+£[\d,]+\s*$")
    rows = []
    for line in lines:
        found = a_row.match(line)
        if found is None:
            continue
        month = MONTHS.index(found[2].lower()) + 1
        day = pd.Timestamp(year=year, month=month, day=int(found[1]))
        rows.append({"auction_date": day, "clearing_price_gbp_per_t": float(found[3])})
    return rows


def pdf_lines(path):
    text = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True,
                          text=True, check=True).stdout
    return text.splitlines()


def uk_auctions():
    out = PRICES / "uk_ets_auctions_2021_2023.csv"
    if out.exists():
        print(f"skip {out} (exists; delete it to rebuild)")
        return
    reports = {}
    for name, url in carbon.UK_ETS_REPORTS.items():
        reports[name] = fetch(url, RAW / "uk_ets" / f"functioning_of_uk_carbon_market_{name}.pdf",
                              check=carbon.magic(b"%PDF", "PDF"),
                              note="UK ETS Authority report, OGL v3")
    # The report of 2021-22 holds both years: the table of 2022 follows the heading line
    # "Scheme year 2022" (the same words also stand in the table of contents, with dots).
    lines = pdf_lines(reports["2021_22"])
    heading = None
    for number, line in enumerate(lines):
        if line.strip() == "Scheme year 2022":
            heading = number
    if heading is None:
        raise ValueError("heading 'Scheme year 2022' not found in the report of 2021-22")
    rows = uk_auctions_of(lines[:heading], 2021) + uk_auctions_of(lines[heading:], 2022)
    rows += uk_auctions_of(pdf_lines(reports["2023"]), 2023)
    table = pd.DataFrame(rows)
    for year, expected in UK_YEARS.items():
        found = int((table["auction_date"].dt.year == year).sum())
        if found != expected:
            raise ValueError(f"{found} auctions read for {year}, the report lists {expected}")
    if not table["auction_date"].is_monotonic_increasing:
        raise ValueError("auction dates are not in order")
    for day in table["auction_date"]:
        if day.day_of_week != WEDNESDAY:
            raise ValueError(f"auction date {day:%d %b %Y} is not a Wednesday")
    save_df_atomic(out, table, index=False, date_format="%Y-%m-%d")
    print(f"saved {out}: {len(table)} auctions, {table['auction_date'].min():%d %b %Y} "
          f"to {table['auction_date'].max():%d %b %Y}")


# ---------------------------------------------------------------- UK CCM monthly averages
def table_cells(row_html):
    cells = []
    for cell in re.findall(r"<t[hd].*?</t[hd]>", row_html, re.S):
        text = re.sub(r"<[^>]+>", "", cell)
        cells.append(text.replace("&nbsp;", " ").replace("&amp;", "&").strip())
    return cells


def ccm_monthly():
    out = PRICES / "uk_ets_ccm_monthly_avg_2021_2023.csv"
    if out.exists():
        print(f"skip {out} (exists; delete it to rebuild)")
        return
    raw = fetch(CCM_PAGE, RAW / "uk_ets" / "ccm_trigger_and_average_prices_full_tables.json",
                note="gov.uk CCM trigger prices and average monthly prices, full tables, OGL v3")
    body = json.loads(raw.read_text(encoding="utf-8"))["details"]["body"]
    # Each row: month of the decision, reference period, trigger price, the 3 or 6 months
    # monitored (the months just before the decision month), their average prices, decision.
    prices = {}
    for row_html in re.findall(r"<tr.*?</tr>", body, re.S):
        cells = table_cells(row_html)
        if len(cells) < 6 or not re.fullmatch(r"[A-Z][a-z]{2}-\d\d", cells[0]):
            continue
        decision_month = pd.Period(pd.to_datetime(cells[0], format="%b-%y"), "M")
        monitored = [name.strip() for name in cells[3].split(",")]
        for k, name in enumerate(monitored):
            month = decision_month - (len(monitored) - k)
            if name[:3].lower() != MONTHS[month.month - 1]:
                raise ValueError(f"row {cells[0]}: month {name} is not {month}")
            found = re.fullmatch(r"£\s*([\d.]+)", cells[4 + k])
            if found is None:
                continue  # "TBD"
            price = float(found[1])
            if month in prices and prices[month] != price:
                raise ValueError(f"{month}: two different prices, {prices[month]} and {price}")
            prices[month] = price
    rows = []
    for month in pd.period_range(CCM_FIRST_MONTH, CCM_LAST_MONTH, freq="M"):
        if month not in prices:
            raise ValueError(f"no CCM average price for {month}")
        rows.append({"month": str(month), "ccm_monthly_avg_gbp_per_t": prices[month]})
    table = pd.DataFrame(rows)
    save_df_atomic(out, table, index=False)
    print(f"saved {out}: {len(table)} months, {CCM_FIRST_MONTH} to {CCM_LAST_MONTH}")


# ---------------------------------------------------------------- Energy Map (one call)
def energymap():
    token = os.environ.get("ENERGYMAP_TOKEN", "")
    if token == "":
        raise ValueError("set ENERGYMAP_TOKEN to the Energy Map API key")
    today = datetime.now().astimezone().date().isoformat()
    month = today[:7]
    calls_today = 0
    calls_this_month = 0
    if ENERGYMAP_LOG.exists():
        for line in ENERGYMAP_LOG.read_text(encoding="utf-8").splitlines():
            if line.startswith(today):
                calls_today = calls_today + 1
            if line.startswith(month):
                calls_this_month = calls_this_month + 1
    print(f"Energy Map: {calls_this_month} calls logged this month (limit 10)")
    if calls_today > 0:
        raise ValueError(f"an Energy Map call was already made today (see {ENERGYMAP_LOG})")

    headers = dict(HEADERS)
    headers["Authorization"] = f"Token {token}"
    params = {"format": "csv", "language": "uk"}
    answer = requests.get(ENERGYMAP_URL, params=params, headers=headers, timeout=300)
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    ENERGYMAP_LOG.parent.mkdir(parents=True, exist_ok=True)
    with ENERGYMAP_LOG.open("a", encoding="utf-8") as log:
        log.write(f"{now} status {answer.status_code} bytes {len(answer.content)}\n")
    if answer.status_code != 200:
        raise ValueError(f"HTTP {answer.status_code}: {answer.text[:200]!r} (not retried)")
    if not answer.content.startswith(b"date,hub_name,"):
        raise ValueError("the answer is not the gas hub CSV")

    disposition = answer.headers.get("content-disposition", "")
    served = re.search(r"filename=(\d{4})_(\d\d)_(\d\d)_", disposition)
    if served is None:
        raise ValueError(f"no file date in {disposition!r}")
    out = RAW / f"energymap_eex_gas_hub_spot_{served[1]}-{served[2]}-{served[3]}.csv"
    if out.exists():
        print(f"skip {out} (the API served the same file again)")
        return
    write_atomic(out, answer.content)
    record(out, ENERGYMAP_URL + "?format=csv&language=uk",
           note="Energy Map, Prices at European gas hubs (spot market), EEX data, Ukrainian file")
    print(f"saved {out} ({len(answer.content):,} bytes)")


# ---------------------------------------------------------------- Belgian gas, 8 Dec 2022 - 23 Jan 2023
def egsi_day():
    for path in (fp.EGSI_WAYBACK, fp.EGSI_REBUILT):
        if path.exists():
            print(f"skip {path.name} (exists; delete it to rebuild)")
            return
    table = fp.rebuild_egsi_day(fp.read_energymap(), fp.gas_ttf())
    save_df_atomic(fp.EGSI_REBUILT, table, sep=";", index=False)
    from_index = int((table["Source"] == "eex_eod_index").sum())
    print(f"saved {fp.EGSI_REBUILT.name}: {from_index} days from the EEX end-of-day index, "
          f"{len(table) - from_index} from TTF + spread")


def main(arguments):
    failures = Failures()
    failures.run("eu_auctions", eu_auctions)
    failures.run("uk_auctions", uk_auctions)
    failures.run("ccm_monthly", ccm_monthly)
    if "--energymap" in arguments:
        failures.run("energymap", energymap)
    else:
        print("Energy Map not called (add --energymap; 10 calls per month)")
    failures.run("egsi_day", egsi_day)
    failures.exit()


if __name__ == "__main__":
    main(sys.argv[1:])
