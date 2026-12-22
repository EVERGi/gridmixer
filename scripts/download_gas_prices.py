"""Download the daily gas price sources, one hub per zone (PLAN.md Phase 3 (c), WP1).

Decided 15-16 Nov 2026 (temp_phase3_log.md 5.70-5.75):
    DE    THE VTP daily average price         Trading Hub Europe DataExport API
    FR    PEG "Prix moyen" (zone TRF)         NaTran Smart portal (chart endpoint)
    GB    System Average Price (SAP)          ONS dataset (xlsx)
    NL    TTF (EEX TTF day index)             Gasradar.be daily CSV (CC BY 4.0)
    BE    ZTP, built later from               - data/raw/energymap_eex_gas_hub_spot_*.csv
                                                (EEX spot data, saved by
                                                download_carbon_and_energymap.py --energymap)
                                              - archived EEX EGSI Day file (Wayback, 47 days)
                                              - Elexys monthly EEX ZTP averages (validation)

    python scripts/download_gas_prices.py            # 2022 and 2023
    python scripts/download_gas_prices.py 2019 2020

THE starts in October 2021 and NaTran's zone TRF in November 2018: earlier periods are
skipped, and the model uses the TTF price there. This year's THE file and this month's
NaTran file stop at today: delete them to fetch the rest later.

Raw files only, under data/raw/gas/ (parsing, gas-day mapping, GCV->NCV and FX happen in
the WP2/WP3 builder, not here). Each year also gets 31 Dec of the year before: the gas
day runs 06:00-06:00 CET, so 1 Jan 00:00-06:00 belongs to the gas day of 31 Dec.

Existing files are skipped, writes are atomic, every file is recorded in
data/raw/MANIFEST.jsonl, failures are listed at the end (exit 1; re-run retries only those).
Licences / terms: THE "Copying requires prior written consent of THE" (used, not
republished); NaTran public market data; ONS Open Government Licence; Gasradar CC BY 4.0;
EEX data (Energy Map, Wayback) used, not republished (EEX permission needed for that).
"""

import re
import sys
import time
import xml.etree.ElementTree as ET
from datetime import date
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download_utils import Failures, fetch, get, not_html  # noqa: E402

OUT = Path("data/raw/gas")
TODAY = date.today()
DAYS_LATE = 7   # prices come a day or two after the gas day

THE_URL = "https://api.tradinghub.eu/api/dataexport/xmlexport/PricesEnergyImbalance"
NATRAN_URL = "https://smart.natrangroupe.com/api/v1/fr/prix_bourse/graph/TRF"
THE_FIRST_DAY = date(2021, 10, 1)
NATRAN_FIRST_MONTH = pd.Period("2018-11", "M")
# ONS "System average price (SAP) of gas": each edition holds the full series since 2018;
# the newest one linked from the page is taken.
ONS_SITE = "https://www.ons.gov.uk"
ONS_PAGE = ONS_SITE + "/economy/economicoutputandproductivity/output/datasets/systemaveragepricesapofgas"
ONS_LINK = re.compile(r"/file\?uri=[^\"' ]*/systemaveragepricesapofgas/(\d{4})/[^\"' ]*\.xlsx")
GASRADAR_URL = "https://gasradar.be/data/gasprijs-per-dag.csv"
# The only archived copy of EEX's former free EGSI Day file (captured 2023-01-23 11:53:50,
# 47 delivery days 8 Dec 2022 - 23 Jan 2023; temp_phase3_log.md 5.70). "id_" = raw file.
WAYBACK_EGSI_DAY = ("https://web.archive.org/web/20230123115350id_/"
                    "https://gasandregistry.eex.com/Gas/EGSI/EGSI_Day_45_Days.csv")
# Elexys page with the monthly EEX ZTP spot averages (values in the page's embedded JSON).
ELEXYS_ZTP = "https://www.elexys.be/en/insights/eex-ztp-gas-spot"


def is_zip(content):
    if not content.startswith(b"PK"):
        raise ValueError("not an xlsx (zip) file")


def the_check(min_days):
    def check(content):
        root = ET.fromstring(content)
        days = [e.findtext("Gasday") for e in root]
        prices = [e.findtext("VTPDailyAveragePrice") for e in root]
        units = {e.findtext("Unit") for e in root}
        if len(days) < min_days or sum(p is not None for p in prices) < min_days:
            raise ValueError(f"only {len(days)} gas days, expected >= {min_days}")
        if units != {"EUR/MWh"}:
            raise ValueError(f"unexpected units {units}")
    return check


def days_expected(first, last):
    """Gas days from first to last that must have a price: all of them, up to DAYS_LATE days
    ago when the period is not over."""
    days = (last - first).days + 1
    if last >= TODAY:
        days = max((TODAY - first).days - DAYS_LATE, 1)
    return days


def the_year(year):
    # 31 Dec of the year before .. 31 Dec of the year (gas days)
    first = max(date(year - 1, 12, 31), THE_FIRST_DAY)
    last = date(year, 12, 31)
    if last < THE_FIRST_DAY:
        print(f"skip THE {year}: the source starts on {THE_FIRST_DAY}")
        return
    fetch(THE_URL, OUT / f"the_prices_energy_imbalance_{year}.xml",
          params={"startDate": f"{first}", "endDate": f"{min(last, TODAY)}"},
          check=the_check(days_expected(first, last)), note="THE DataExport API, field VTPDailyAveragePrice")


def natran_check(min_days):
    def check(content):
        text = content.decode("utf-8", errors="replace")
        n_days = text.count("<category label=")
        if "Prix moyen" not in text or n_days < min_days:
            raise ValueError(f"no 'Prix moyen' series or only {n_days} days, expected >= {min_days}")
    return check


def ons_sap():
    editions = {}
    for found in ONS_LINK.finditer(get(ONS_PAGE).text):
        editions[int(found[1])] = ONS_SITE + found[0]
    if len(editions) == 0:
        raise ValueError(f"no edition found on {ONS_PAGE}")
    newest = max(editions)
    fetch(editions[newest], OUT / f"ons_sap_{newest}_edition.xlsx", check=is_zip,
          note="ONS System Average Price of gas, OGL v3")


def natran_month(month):
    first = month.start_time.date()
    last = month.end_time.date()
    if month < NATRAN_FIRST_MONTH:
        print(f"skip NaTran {month}: the source starts in {NATRAN_FIRST_MONTH}")
        return
    if first > TODAY:
        return
    fetch(NATRAN_URL, OUT / "natran_peg_trf" / f"TRF_{month}.xml",
          params={"startDate": f"{first}", "endDate": f"{min(last, TODAY)}"},
          check=natran_check(days_expected(first, last)), note="NaTran Smart, PEG zone TRF, series 'Prix moyen' (EUR/MWh 25C GCV)")
    time.sleep(0.5)


def wayback_egsi_day():
    """Not counted as a failure: the archive answers 404 since December 2026, and
    download_carbon_and_energymap.py rebuilds these days without the file."""
    try:
        fetch(WAYBACK_EGSI_DAY, OUT / "eex_egsi_day_45days_wayback_20230123.csv", check=not_html,
              note="Internet Archive capture of EEX EGSI_Day_45_Days.csv, 2023-01-23")
    except requests.HTTPError as problem:
        print(f"no archived EGSI Day file ({problem}): download_carbon_and_energymap.py rebuilds it")


def main(years):
    failures = Failures()
    for year in years:
        failures.run(f"the_{year}", lambda y=year: the_year(y))
        for month in pd.period_range(f"{year - 1}-12", f"{year}-12", freq="M"):
            failures.run(f"natran_{month}", lambda m=month: natran_month(m))
    failures.run("ons_sap", ons_sap)
    failures.run("gasradar", lambda: fetch(
        GASRADAR_URL, OUT / f"gasradar_gasprijs_per_dag_{TODAY}.csv", check=not_html,
        note="Gasradar.be, EEX TTF day index via EnergyZero, CC BY 4.0"))
    failures.run("wayback_egsi_day", wayback_egsi_day)
    failures.run("elexys_ztp_page", lambda: fetch(
        ELEXYS_ZTP, OUT / "elexys_eex_ztp_gas_spot.html",
        note="Elexys monthly EEX ZTP spot averages (validation target)"))
    energymap = sorted(Path("data/raw").glob("energymap_eex_gas_hub_spot_*.csv"))
    if len(energymap) == 0:
        print("no Energy Map file yet: run download_carbon_and_energymap.py --energymap")
    else:
        print(f"found {energymap[-1]} (not re-fetched)")
    failures.exit()


if __name__ == "__main__":
    main([int(a) for a in sys.argv[1:]] or [2022, 2023])
