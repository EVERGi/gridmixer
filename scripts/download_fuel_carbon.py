"""Download fuel, carbon, FX, plant-vintage and CO2-target sources (PLAN.md Phase 3 (c), WP1).

    python scripts/download_fuel_carbon.py

Sources confirmed 15 Nov 2026 (temp_phase3_log.md 5.67-5.68), raw files under data/raw/:
- World Bank Pink Sheet monthly xlsx (CC BY 4.0): "Coal, South African" (main coal price),
  "Coal, Australian" (sensitivity), "Crude oil, Brent" (oil).
  The address changes with each release: it is read from WORLD_BANK_PAGE, and the file name
  holds the month of the download.
- ECB reference rates (Data Portal API): GBP per EUR daily, USD per EUR monthly, from
  December 2016 to today (year of the download in the file name).
- UK ETS Authority, "Functioning of the UK carbon market" reports (OGL v3), one per year
  (a new one each autumn, found on gov.uk): download_carbon_and_energymap.py reads the auction clearing prices from these PDFs.
- DESNZ Final UK GHG emissions statistics 1990-2024, data tables (Table 1.3: power
  stations CO2 by fuel) -> GB direct-CO2 target.
- NISRA/DAERA NI GHG inventory 1990-2023 bulletin (HTML): NI electricity-supply emissions,
  subtracted from the UK total (NI is not in the GB zone).
- euets.info EUTL database (Abrell, version Oct 2024): installation NACE codes + verified
  emissions -> direct-CO2 targets for BE/FR/NL/DE_LU (power filter NACE 35.11 / 35).
- powerplantmatching powerplants.csv (CC BY 4.0), pinned to the latest commit that touched
  the file (sha written into the file name and the manifest): unit commissioning years
  (vintage shares within each ENTSO-E type).

Not downloaded (literature constants, already confirmed): DIW DD72/DD92 (efficiency by
vintage, variable O&M, lignite and uranium prices), IPCC 2006 Table 2.2 (fuel factors),
CPS GBP 18/t (HMT OOTLAR). EU ETS auction prices: download_carbon_and_energymap.py.

Existing files are skipped, writes are atomic, every file is recorded in
data/raw/MANIFEST.jsonl, failures are listed at the end (exit 1; re-run retries only those).
price_signals/fuel_prices.py reads the newest file of each source.
"""

import re
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download_utils import Failures, fetch, get, not_html  # noqa: E402

RAW = Path("data/raw")

TODAY = date.today()

WORLD_BANK_PAGE = "https://www.worldbank.org/en/research/commodity-markets"
WORLD_BANK_LINK = re.compile(r"https://thedocs\.worldbank\.org/[^\"' ]*CMO-Historical-Data-Monthly\.xlsx")
ECB = "https://data-api.ecb.europa.eu/service/data/EXR/"
GOV_UK = "https://www.gov.uk"
# gov.uk's list of the yearly reports "Functioning of the UK carbon market"
UK_ETS_COLLECTION = GOV_UK + "/api/content/government/collections/functioning-of-the-uk-carbon-market"
DESNZ_GHG = ("https://assets.publishing.service.gov.uk/media/6982294819d3abdb495f37ce/"
             "final-greenhouse-gas-emissions-tables-2024.xlsx")
NISRA_NI = ("https://datavis.nisra.gov.uk/daera/"
            "northern-ireland-greenhouse-gas-inventory-1990-2023-statistical-bulletin.html")
EUETS_ZIP = "https://euets-info-public.s3.eu-central-1.amazonaws.com/eutl_2024_202410.zip"
EUETS_DOC = ("https://euets-info-public.s3.eu-central-1.amazonaws.com/"
             "Description_EUTL_database.pdf")
PPM_COMMITS = "https://api.github.com/repos/PyPSA/powerplantmatching/commits"
PPM_RAW = "https://raw.githubusercontent.com/PyPSA/powerplantmatching/{sha}/powerplants.csv"


def magic(prefix, what):
    def check(content):
        if not content.startswith(prefix):
            raise ValueError(f"not a {what} file")
    return check


def ecb_check(content):
    if b"OBS_VALUE" not in content[:2000]:
        raise ValueError("no OBS_VALUE column: not an ECB csvdata response")


def world_bank():
    links = sorted(set(WORLD_BANK_LINK.findall(get(WORLD_BANK_PAGE).text)))
    if len(links) != 1:
        raise ValueError(f"expected one 'Monthly prices' link on {WORLD_BANK_PAGE}, found {links}")
    fetch(links[0], RAW / f"worldbank_cmo_historical_data_monthly_{TODAY:%Y-%m}.xlsx",
          check=magic(b"PK", "xlsx"), note="World Bank Pink Sheet monthly, CC BY 4.0")


def uk_ets_reports():
    """Download every report of UK_ETS_COLLECTION; returns {years in its title: PDF}, e.g.
    {(2021, 2022): ..._2021_22.pdf, (2023,): ..._2023.pdf}."""
    reports = {}
    for document in get(UK_ETS_COLLECTION).json()["links"]["documents"]:
        years = tuple(sorted(int(year) for year in re.findall(r"20\d\d", document["title"])))
        if len(years) == 0:
            raise ValueError(f"no year in the title {document['title']!r}")
        name = str(years[0])
        for year in years[1:]:
            name += f"_{year % 100}"
        links = []
        for attachment in get(GOV_UK + document["api_path"]).json()["details"]["attachments"]:
            if attachment.get("content_type") == "application/pdf":
                links.append(attachment["url"])
        if len(links) != 1:
            raise ValueError(f"expected one PDF for {document['title']!r}, found {links}")
        reports[years] = fetch(links[0], RAW / "uk_ets" / f"functioning_of_uk_carbon_market_{name}.pdf",
                               check=magic(b"%PDF", "PDF"), note="UK ETS Authority report, OGL v3")
    if len(reports) == 0:
        raise ValueError(f"no reports in {UK_ETS_COLLECTION}")
    return reports


def powerplantmatching():
    existing = sorted((RAW / "powerplantmatching").glob("powerplants_*.csv"))
    if existing:
        print(f"skip {existing[-1]} (exists; delete it to re-download)")
        return
    commits = get(PPM_COMMITS, params={"path": "powerplants.csv", "per_page": 1}).json()
    sha, date = commits[0]["sha"], commits[0]["commit"]["committer"]["date"]
    print(f"powerplantmatching powerplants.csv: latest commit {sha[:10]} ({date})")
    fetch(PPM_RAW.format(sha=sha), RAW / "powerplantmatching" / f"powerplants_{sha[:10]}.csv",
          check=not_html, note=f"powerplantmatching commit {sha} ({date}), data CC BY 4.0")


def main():
    f = Failures()
    f.run("world_bank", world_bank)
    f.run("ecb_gbp_daily", lambda: fetch(
        ECB + "D.GBP.EUR.SP00.A", RAW / f"ecb_exr_gbp_per_eur_daily_2016_{TODAY.year}.csv", check=ecb_check,
        params={"startPeriod": "2016-12-01", "endPeriod": f"{TODAY}", "format": "csvdata"}))
    f.run("ecb_usd_monthly", lambda: fetch(
        ECB + "M.USD.EUR.SP00.A", RAW / f"ecb_exr_usd_per_eur_monthly_2016_{TODAY.year}.csv", check=ecb_check,
        params={"startPeriod": "2016-12", "endPeriod": f"{TODAY:%Y-%m}", "format": "csvdata"}))
    f.run("uk_ets_reports", uk_ets_reports)
    f.run("desnz_ghg", lambda: fetch(
        DESNZ_GHG, RAW / "desnz_final_ghg_emissions_tables_2024.xlsx",
        check=magic(b"PK", "xlsx"), note="DESNZ final UK GHG statistics 1990-2024, Table 1.3"))
    f.run("nisra_ni", lambda: fetch(
        NISRA_NI, RAW / "nisra_ni_ghg_inventory_1990_2023_bulletin.html",
        note="NI electricity-supply emissions, subtracted from the UK total"))
    f.run("euets_zip", lambda: fetch(
        EUETS_ZIP, RAW / "euets" / "eutl_2024_202410.zip", check=magic(b"PK", "zip"),
        note="euets.info EUTL database, version Oct 2024", timeout=600))
    f.run("euets_doc", lambda: fetch(
        EUETS_DOC, RAW / "euets" / "Description_EUTL_database.pdf",
        check=magic(b"%PDF", "PDF")))
    f.run("powerplantmatching", powerplantmatching)
    f.exit()


if __name__ == "__main__":
    main()
