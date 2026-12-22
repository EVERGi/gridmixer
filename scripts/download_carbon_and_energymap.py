"""Download or rebuild the five price files that were made by hand.

    python scripts/download_carbon_and_energymap.py
    ENERGYMAP_TOKEN=<key> python scripts/download_carbon_and_energymap.py --energymap

Run it after download_fuel_carbon.py and download_gas_prices.py: it reads their files.

Builds three files of data/prices/ from public sources (no account needed):

- eex_eua_auction_daily_2017_<this year>.csv: every successful auction of general allowances
  (contract T3PA: EU, Germany, Poland, Northern Ireland) in the EEX "Emission Spot Primary
  Market Auction Report". Auctions of aviation allowances (contract EAA3) are left out.
  The archive of yearly reports is linked from EEX_PAGE; EEX renames it each January
  (2012-2025, 2012-2026, ...), so its current address is read from that page. The report of
  this year is EEX_THIS_YEAR. The reports before 2020 are .xls files, read with xlrd.
- uk_ets_auctions_2021_<last year>.csv: the auction tables of the UK ETS Authority reports
  "Functioning of the UK carbon market", the PDFs that scripts/download_fuel_carbon.py
  finds on gov.uk (a new report comes out each autumn). The number of auctions read is
  checked against the number that the report states. Needs pdftotext (poppler-utils).
- uk_ets_ccm_monthly_avg_2021_<last year>.csv: the monthly average prices of the Cost
  Containment Mechanism, from the gov.uk page "CCM trigger prices and average monthly
  prices: full tables" (May 2021 to the last published month).

price_signals/fuel_prices.py reads all files of each kind together.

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

Existing files are skipped (delete a file to rebuild it, e.g. with this year's new auctions), raw downloads are recorded in
data/raw/MANIFEST.jsonl, failures are listed at the end (exit 1).
"""

import json
import os
import re
import subprocess
import sys
import zipfile
from datetime import date, datetime
from pathlib import Path

import pandas as pd
import requests
import xlrd

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import download_fuel_carbon as carbon  # noqa: E402
from _download_utils import HEADERS, Failures, fetch, get, record, save_df_atomic, write_atomic  # noqa: E402
from price_signals import fuel_prices as fp  # noqa: E402

RAW = Path("data/raw")
PRICES = Path("data/prices")
TODAY = date.today()

EEX_SITE = "https://www.eex.com"
EEX_PAGE = EEX_SITE + "/en/markets/environmental-markets/eu-ets-auctions"
EEX_ARCHIVE_LINK = re.compile(
    r"/fileadmin/[^\"' ]*/emission-spot-primary-market-auction-report-2012-\d{4}-data\.zip")
EEX_THIS_YEAR = ("https://public.eex-group.com/eex/eua-auction-report/"
                 f"emission-spot-primary-market-auction-report-{TODAY.year}-data.xlsx")
FIRST_EU_YEAR = 2017  # the price of 31 Dec 2017 is needed for 2018
EU_SHEETS = ["Primary Market Auction", "EU ETS1"]  # "EU ETS1" from 2026 on

WEDNESDAY = 2
MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]

CCM_PAGE = ("https://www.gov.uk/api/content/government/publications/"
            "taking-part-in-the-uk-emissions-trading-scheme-markets/"
            "cost-containment-mechanism-ccm-trigger-prices-and-average-monthly-prices-full-table")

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


def eu_report_files():
    """The yearly reports FIRST_EU_YEAR..this year as .xls or .xlsx files in data/raw/carbon/."""
    folder = RAW / "carbon"
    url = eex_archive_url()
    archive = fetch(url, folder / Path(url).name, check=carbon.magic(b"PK", "zip"),
                    note="EEX Emission Spot Primary Market Auction Report, yearly archive")
    reports = {}
    with zipfile.ZipFile(archive) as z:
        for member in z.namelist():
            found = re.search(r"report-(\d{4})-data\.(xlsx?)$", member)
            if found is None or int(found[1]) < FIRST_EU_YEAR:
                continue
            year = int(found[1])
            report = folder / f"eex_auction_report_{year}.{found[2]}"
            if not report.exists():
                write_atomic(report, z.read(member))
            reports[year] = report
    for year in range(FIRST_EU_YEAR, TODAY.year):
        if year not in reports:
            raise ValueError(f"no report of {year} in {archive.name}: EEX has not added it yet, or delete "
                             "the archive to download it again")
    this_year = folder / f"eex_auction_report_{TODAY.year}_{TODAY}.xlsx"
    reports[TODAY.year] = fetch(EEX_THIS_YEAR, this_year, check=carbon.magic(b"PK", "xlsx"),
                                note=f"EEX Emission Spot Primary Market Auction Report {TODAY.year}")
    return reports


def column_letter(index):
    """0 -> "A", 25 -> "Z", 26 -> "AA": the column names of fuel_prices.read_xlsx_sheet."""
    letters = ""
    number = index + 1
    while number > 0:
        number, rest = divmod(number - 1, 26)
        letters = chr(ord("A") + rest) + letters
    return letters


def read_xls_sheet(path, sheet):
    """An old Excel (.xls) sheet as fuel_prices.read_xlsx_sheet gives a .xlsx sheet: one dict per row,
    column letter -> cell text (dates stay Excel day numbers)."""
    book = xlrd.open_workbook(path)
    if sheet not in book.sheet_names():
        raise ValueError(f"{path.name}: no sheet {sheet!r}")
    rows = []
    table = book.sheet_by_name(sheet)
    for number in range(table.nrows):
        row = {}
        for index, cell in enumerate(table.row(number)):
            if cell.ctype == xlrd.XL_CELL_EMPTY:
                continue
            row[column_letter(index)] = str(cell.value)
        rows.append(row)
    return rows


def eu_auctions_of(report):
    sheet = None
    for name in EU_SHEETS:
        try:
            if report.suffix == ".xls":
                sheet = read_xls_sheet(report, name)
            else:
                sheet = fp.read_xlsx_sheet(report, name)
        except ValueError:
            continue
    if sheet is None:
        raise ValueError(f"{report.name}: none of the sheets {EU_SHEETS}")
    header = None
    for number, row in enumerate(sheet):
        if row.get("B") == "Date":
            header = number
    if header is None:
        raise ValueError(f"{report.name}: header row not found")
    # Find the columns by name: the reports before 2020 have no column "Status".
    columns = {}
    for letter, name in sheet[header].items():
        columns[name] = letter
    contract = columns["Contract"]
    price = columns["Auction Price €/tCO2"]
    status = columns.get("Status", None)
    rows = []
    for row in sheet[header + 1:]:
        if row.get(contract) != "T3PA":
            continue
        if status is not None and row.get(status) != "successful":
            continue
        try:
            value = float(row.get(price))
        except (TypeError, ValueError):
            continue  # no price: auction cancelled
        day = pd.Timestamp("1899-12-30") + pd.Timedelta(days=int(float(row["B"])))
        rows.append({"date": day, "eua_auction_price_eur_per_t": value})
    return rows


def eu_auctions():
    reports = eu_report_files()
    rows = []
    for year in sorted(reports):
        rows += eu_auctions_of(reports[year])
    table = pd.DataFrame(rows).sort_values("date")
    if table["date"].duplicated().any():
        raise ValueError("two auctions of general allowances on one day")
    first, last = table["date"].min().year, table["date"].max().year
    out = PRICES / f"eex_eua_auction_daily_{first}_{last}.csv"
    if out.exists():
        print(f"skip {out} (exists; delete it to rebuild)")
        return
    save_df_atomic(out, table, index=False, date_format="%Y-%m-%d")
    print(f"saved {out}: {len(table)} auctions, {table['date'].min():%d %b %Y} "
          f"to {table['date'].max():%d %b %Y}")


# ---------------------------------------------------------------- UK auctions (reports)
UK_ROW = re.compile(r"\s*(\d{1,2})[ -]([A-Za-z]{3})[a-z]*\s+([\d,]+)\s+(.*)$")
POUNDS = re.compile(r"£([\d,]+(?:\.\d+)?)")


def uk_auctions_of(lines, year):
    """The rows of an auction table, e.g. '10 Jan  2,759,000  £37.02  4,760,500  21  15
    £102,138,180': date, UKAs auctioned, then columns that differ between reports, and the
    revenue last. The clearing price is the £ amount that, times the UKAs auctioned, gives
    the revenue (to the pound); lines where none does are not auction rows."""
    rows = []
    for line in lines:
        found = UK_ROW.match(line)
        if found is None or found[2].lower() not in MONTHS:
            continue
        amounts = [float(text.replace(",", "")) for text in POUNDS.findall(found[4])]
        if len(amounts) < 2:
            continue
        auctioned = float(found[3].replace(",", ""))
        revenue = amounts[-1]
        price = None
        for amount in amounts[:-1]:
            if price is None and abs(auctioned * amount - revenue) < 1.0:
                price = amount
        if price is None:
            continue
        day = pd.Timestamp(year=year, month=MONTHS.index(found[2].lower()) + 1, day=int(found[1]))
        rows.append({"auction_date": day, "clearing_price_gbp_per_t": price})
    return rows


def pdf_lines(path):
    text = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True,
                          text=True, check=True).stdout
    return text.splitlines()


def scheme_years(lines, years):
    """{year: its lines}. A report on several years has a heading "Scheme year <year>" above
    the table of each year; the same heading stands earlier in the summary: the last counts."""
    if len(years) == 1:
        return {years[0]: lines}
    starts = {}
    for number, line in enumerate(lines):
        for year in years:
            if line.strip() == f"Scheme year {year}":
                starts[year] = number
    if sorted(starts) != sorted(years):
        raise ValueError(f"headings 'Scheme year' found for {sorted(starts)}, expected {sorted(years)}")
    parts = {}
    for year in years:
        end = len(lines)
        for start in starts.values():
            if starts[year] < start < end:
                end = start
        parts[year] = lines[starts[year]:end]
    return parts


def stated_count(lines):
    """The number of auctions that a report states ("All 25 auctions ..."); None when it does not."""
    counts = set(re.findall(r"\bAll (\d+) auctions\b", " ".join(" ".join(lines).split())))
    if len(counts) > 1:
        raise ValueError(f"the report states several numbers of auctions: {sorted(counts)}")
    if len(counts) == 0:
        return None
    return int(counts.pop())


def uk_auctions():
    rows = []
    for years, report in sorted(carbon.uk_ets_reports().items()):
        for year, lines in scheme_years(pdf_lines(report), years).items():
            found = uk_auctions_of(lines, year)
            stated = stated_count(lines)
            if stated is None:
                print(f"  {year}: {len(found)} auctions read; the report does not state their number")
            elif stated != len(found):
                raise ValueError(f"{len(found)} auctions read for {year}, the report states {stated}")
            rows += found
    table = pd.DataFrame(rows).sort_values("auction_date")
    if table["auction_date"].duplicated().any():
        raise ValueError("two UK auctions on one day")
    for day in table["auction_date"]:
        if day.day_of_week != WEDNESDAY:
            raise ValueError(f"auction date {day:%d %b %Y} is not a Wednesday")
    out = PRICES / f"uk_ets_auctions_{table['auction_date'].min().year}_{table['auction_date'].max().year}.csv"
    if out.exists():
        print(f"skip {out} (exists; delete it to rebuild)")
        return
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
    raw = fetch(CCM_PAGE, RAW / "uk_ets" / f"ccm_trigger_and_average_prices_full_tables_{TODAY}.json",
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
    first_month, last_month = min(prices), max(prices)
    rows = []
    for month in pd.period_range(first_month, last_month, freq="M"):
        if month not in prices:
            raise ValueError(f"no CCM average price for {month}")
        rows.append({"month": str(month), "ccm_monthly_avg_gbp_per_t": prices[month]})
    out = PRICES / f"uk_ets_ccm_monthly_avg_{first_month.year}_{last_month.year}.csv"
    if out.exists():
        print(f"skip {out} (exists; delete it to rebuild)")
        return
    table = pd.DataFrame(rows)
    save_df_atomic(out, table, index=False)
    print(f"saved {out}: {len(table)} months, {first_month} to {last_month}")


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
