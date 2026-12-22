"""Download ENTSO-E data for one neighbouring zone and year (PLAN.md Phase 3 (c), WP1).

Run from the repo root (paths are relative):

    python scripts/download_entsoe_neighbours.py FR 2022
    python scripts/download_entsoe_neighbours.py NL 2023
    python scripts/download_entsoe_neighbours.py DE_LU 2022

Zones: FR, NL, DE_LU. BE has its own script (download_entsoe_generation.py). GB is not on
ENTSO-E after Brexit (temp_phase3_log.md 5.67): see download_gb.py.

Per zone: data/entsoe_{zone}_{year}_{name}.csv for generation per type, load, installed
capacity per type, day-ahead prices and unavailability of generation units (all revisions
and statuses, raw, as for BE).

Physical flows: one file per border AND direction, data/entsoe_flows/{year}_{from}_{to}.csv,
queried separately (the one-call "allborders" query silently dropped FR-CH and FR-IT_NORD
in a probe, temp_phase3_log.md 5.68 item 5). A border shared by two zones (e.g. FR-DE_LU)
is downloaded once and skipped for the second zone.

Before 1 October 2018 Germany and Luxembourg were in one zone with Austria (DE_AT_LU). For
those months the DE_LU files hold Germany plus Luxembourg, asked as countries (equal to the
zone DE_LU in October-December 2018, for every generation type); the price and the
outages are those of DE_AT_LU, without the Austrian units.

A border without any flow in the year (e.g. a cable not built yet) gets an empty file.

ENTSO-E gives at most 5000 outage documents per query and the client stops there without a
word, which cut the yearly tables of DE_LU and FR: outages are asked month by month, and
again in halves when an answer comes near the limit.

Calendar year in Brussels time (= Paris/Amsterdam/Berlin), as for BE. Existing files are
skipped, writes are atomic, failures are listed at the end (exit 1; re-run retries only
those).
"""

import json
import sys
from pathlib import Path

import pandas as pd
from entsoe import EntsoePandasClient
from entsoe.exceptions import NoMatchingDataError

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _download_utils import Failures, save_df_atomic  # noqa: E402

# Neighbours = entsoe-py NEIGHBOURS minus the pre-Oct-2018 DE_AT_LU zone and FR's
# IT_NORD_FR sub-border (temp_phase3_log.md 5.67 item 3).
NEIGHBOURS = {
    "FR": ["BE", "CH", "DE_LU", "ES", "GB", "IT_NORD"],
    "NL": ["BE", "DE_LU", "GB", "NO_2", "DK_1"],
    "DE_LU": ["AT", "BE", "CH", "CZ", "DK_1", "DK_2", "FR", "NO_2", "NL", "PL", "SE_4"],
}


# First day of the zone DE_LU; before it, DE_AT_LU.
DE_LU_FROM = pd.Timestamp("2018-10-01", tz="Europe/Brussels")
BORDERS_AUSTRIA = ("AT", "CH", "CZ")   # their flows with DE_AT_LU are not those with Germany
AUSTRIAN_EIC = "14"                    # first digits of the codes given out in Austria

NEAR_THE_LIMIT = 4900   # outage documents per answer; ENTSO-E stops at 5000


def two_periods(start, end, before, after):
    """One table over start..end: before(start, end) up to DE_LU_FROM, after(start, end) from
    that day on. A period without data is left out."""
    periods = []
    if start < DE_LU_FROM:
        periods.append((before, start, min(end, DE_LU_FROM)))
    if end > DE_LU_FROM:
        periods.append((after, max(start, DE_LU_FROM), end))
    parts = []
    for query, first, last in periods:
        try:
            parts.append(query(first, last))
        except NoMatchingDataError:
            print(f"  no data from {first:%d %b %Y} to {last:%d %b %Y}")
    if len(parts) == 0:
        raise NoMatchingDataError
    return pd.concat(parts)


def generation(client, zone, start, end):
    def of_zone(first, last):
        return client.query_generation(zone, start=first, end=last, psr_type=None)

    def germany_and_luxembourg(first, last):
        germany = client.query_generation("DE", start=first, end=last, psr_type=None)
        luxembourg = client.query_generation("LU", start=first, end=last, psr_type=None)
        if luxembourg.columns.nlevels == 1:   # no consumption: only the types are named
            luxembourg.columns = pd.MultiIndex.from_product([luxembourg.columns, ["Actual Aggregated"]])
        return germany.add(luxembourg, fill_value=0)

    if zone == "DE_LU":
        return two_periods(start, end, germany_and_luxembourg, of_zone)
    return of_zone(start, end)


def load(client, zone, start, end):
    def of_zone(first, last):
        return client.query_load(zone, start=first, end=last)

    def germany_and_luxembourg(first, last):
        return client.query_load("DE", start=first, end=last).add(
            client.query_load("LU", start=first, end=last), fill_value=0)

    if zone == "DE_LU":
        return two_periods(start, end, germany_and_luxembourg, of_zone)
    return of_zone(start, end)


def day_ahead_prices(client, zone, start, end):
    def of(area):
        return lambda first, last: client.query_day_ahead_prices(area, start=first, end=last)

    if zone == "DE_LU":
        return two_periods(start, end, of("DE_AT_LU"), of("DE_LU"))
    return of(zone)(start, end)


def flow(client, a, b, start, end):
    """Physical flow a -> b."""
    def between(x, y):
        return lambda first, last: client.query_crossborder_flows(x, y, start=first, end=last)

    if a == "DE_LU" and b in BORDERS_AUSTRIA:
        return two_periods(start, end, between("DE", b), between(a, b))
    if b == "DE_LU" and a in BORDERS_AUSTRIA:
        return two_periods(start, end, between(a, "DE"), between(a, b))
    if a == "DE_LU":
        return two_periods(start, end, between("DE_AT_LU", b), between(a, b))
    if b == "DE_LU":
        return two_periods(start, end, between(a, "DE_AT_LU"), between(a, b))
    return between(a, b)(start, end)


def outages_of(client, area, start, end):
    """The outages of a period, asked again in halves while the answer may be cut."""
    try:
        table = client.query_unavailability_of_generation_units(area, start=start, end=end)
    except NoMatchingDataError:
        return []
    documents = len(table[["mrid", "revision"]].drop_duplicates())
    if documents <= NEAR_THE_LIMIT:
        return [table]
    if end - start <= pd.Timedelta(days=1):
        raise ValueError(f"{documents} outage documents for {area} on {start:%d %b %Y}: may be cut")
    middle = start + (end - start) / 2
    return outages_of(client, area, start, middle) + outages_of(client, area, middle, end)


def unavailability(client, zone, start, end):
    """15.1.A-D, raw with all revisions/statuses; the model keeps the latest revision per
    mrid and drops cancelled/withdrawn ones (as for BE)."""
    tables = []
    for first in pd.date_range(start, end, freq="MS", inclusive="left"):
        last = first + pd.DateOffset(months=1)
        if zone == "DE_LU" and first < DE_LU_FROM:
            for table in outages_of(client, "DE_AT_LU", first, last):
                austrian = table["production_resource_id"].str.startswith(AUSTRIAN_EIC, na=False)
                tables.append(table[~austrian])
        else:
            tables += outages_of(client, zone, first, last)
    if len(tables) == 0:
        raise NoMatchingDataError
    # an outage over two months is in both answers
    return pd.concat(tables).reset_index().drop_duplicates().set_index("created_doc_time")


def main(zone, year):
    if zone not in NEIGHBOURS:
        sys.exit(f"zone must be one of {sorted(NEIGHBOURS)} (BE: download_entsoe_generation.py, "
                 "GB: download_gb.py)")
    with Path("entsoe_tokens.json").open("r", encoding="utf-8") as f:
        client = EntsoePandasClient(api_key=json.load(f)["api_key"])
    start = pd.Timestamp(f"{year}-01-01", tz="Europe/Brussels")
    end = pd.Timestamp(f"{year + 1}-01-01", tz="Europe/Brussels")

    queries = {
        "generation": lambda: generation(client, zone, start, end),
        "load": lambda: load(client, zone, start, end),
        "installed_capacity_per_type": lambda: client.query_installed_generation_capacity(
            zone, start=start, end=end, psr_type=None),
        "day_ahead_prices": lambda: day_ahead_prices(client, zone, start, end),
        "unavailability": lambda: unavailability(client, zone, start, end),
    }
    for nb in NEIGHBOURS[zone]:
        for a, b in ((zone, nb), (nb, zone)):
            queries[f"flow_{a}_{b}"] = (
                lambda a=a, b=b: flow(client, a, b, start, end))

    failures = Failures()
    zone_tag = zone.lower()
    for name, query in queries.items():
        if name.startswith("flow_"):
            a, b = _split_flow(name)
            out = Path(f"data/entsoe_flows/{year}_{a}_{b}.csv")
        else:
            out = Path(f"data/entsoe_{zone_tag}_{year}_{name}.csv")
        if out.exists():
            print(f"skip {out} (exists; delete it to re-download)")
            continue

        def job(out=out, name=name, query=query):
            print(f"downloading {zone} {year} {name} ...", flush=True)
            try:
                data = query()
            except NoMatchingDataError:
                if not name.startswith("flow_"):
                    raise
                print(f"  no flow on this border in {year}: empty file")
                data = pd.Series(dtype=float)
            if isinstance(data, pd.Series):
                data = data.rename(name).to_frame()
            save_df_atomic(out, data)
            print(f"saved {out} ({len(data)} rows)")

        failures.run(name, job)
    failures.exit()


def _split_flow(name):
    """'flow_DE_LU_FR' -> ('DE_LU', 'FR'); zone codes may contain '_'."""
    rest = name[len("flow_"):]
    codes = sorted({z for v in NEIGHBOURS.values() for z in v} | set(NEIGHBOURS), key=len,
                   reverse=True)
    for c in codes:
        if rest.startswith(c + "_") and rest[len(c) + 1:] in codes:
            return c, rest[len(c) + 1:]
    raise ValueError(f"cannot split flow name {name!r}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1].upper(), int(sys.argv[2]))
