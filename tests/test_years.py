"""Rules that let the model run on other years than 2022 and 2023: made-up data, no network."""
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from entsoe.exceptions import NoMatchingDataError

from price_signals import data_notes as notes
from price_signals import dispatch_model as dm
from price_signals import fuel_prices as fp
from price_signals import pypsa_inputs as pin
from price_signals import units as be
from price_signals import zone_inputs as zi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_be_units_years as units_script  # noqa: E402
import download_carbon_and_energymap as carbon_script  # noqa: E402
import download_entsoe_neighbours as entsoe_script  # noqa: E402
import download_gb as gb_script  # noqa: E402


@pytest.fixture(autouse=True)
def no_notes():
    notes.NOTES.clear()
    yield
    notes.NOTES.clear()


def test_last_value_is_held_and_noted():
    days = pd.date_range("2025-01-01", "2025-01-05", freq="D")
    held = notes.hold_last(pd.Series([1.0, 2.0, np.nan, np.nan, np.nan], index=days), "price X")
    assert held.tolist() == [1.0, 2.0, 2.0, 2.0, 2.0]
    table = notes.table("2025-01-01", "2025-01-04")
    assert table["warning"].tolist() == [
        "No price X from 03 Jan 2025 to 04 Jan 2025, using the last value, of 02 Jan 2025 instead."]


def test_monthly_series_is_extended_with_its_last_month():
    months = pd.period_range("2025-01", "2025-03", freq="M")
    out = notes.hold_last_month(pd.Series([1.0, 2.0, 3.0], index=months), "coal", pd.Period("2025-05", "M"))
    assert out.tolist() == [1.0, 2.0, 3.0, 3.0, 3.0]
    assert notes.table("2025-01-01", "2025-12-31")["first_day"].tolist() == ["2025-04-01"]


def test_missing_hours_take_the_same_hours_of_another_week():
    hours = pd.date_range("2025-01-01", periods=24 * 21, freq="h", tz="UTC")
    full = pd.Series(np.arange(len(hours), dtype=float), index=hours)
    gap = full.copy()
    gap.iloc[0:10] = np.nan          # nothing a week earlier: a week later
    gap.iloc[200:210] = np.nan       # a week earlier
    out = notes.fill_from_other_week(gap, "load", "Europe/Brussels")
    assert out.iloc[0:10].tolist() == full.iloc[168:178].tolist()
    assert out.iloc[200:210].tolist() == full.iloc[32:42].tolist()
    assert len(notes.table("2025-01-01", "2025-01-31")) == 2


def test_no_gap_no_note():
    hours = pd.date_range("2025-01-01", periods=48, freq="h", tz="UTC")
    notes.fill_from_other_week(pd.Series(1.0, index=hours), "load", "Europe/Brussels")
    assert len(notes.table("2025-01-01", "2025-12-31")) == 0


def test_uk_carbon_price_before_the_uk_market_is_the_eu_price(monkeypatch):
    tables = {
        "eex_eua_auction_daily_*.csv": pd.DataFrame(
            {"date": pd.to_datetime(["2021-05-01"]), "eua_auction_price_eur_per_t": [50.0]}),
        "uk_ets_auctions_*.csv": pd.DataFrame(
            {"auction_date": pd.to_datetime(["2021-05-19"]), "clearing_price_gbp_per_t": [43.99]}),
    }
    monkeypatch.setattr(fp, "all_csv", lambda folder, pattern, column: tables[pattern])
    monkeypatch.setattr(fp, "gbp_per_eur_daily",
                        lambda start, end: pd.Series(0.9, index=pd.date_range(start, end, freq="D")))
    price = fp.uka_gbp_daily("2021-05-17", "2021-05-20")
    assert price.tolist() == pytest.approx([45.0, 45.0, 43.99, 43.99])
    assert "GB was in the EU ETS" in notes.table("2021-01-01", "2021-12-31")["warning"].iloc[0]


def test_empty_flow_file_reads_as_missing_hours(tmp_path, monkeypatch):
    monkeypatch.setattr(zi, "DATA", tmp_path)
    (tmp_path / "entsoe_flows").mkdir()
    (tmp_path / "entsoe_flows" / "2019_NL_DK_1.csv").write_text(",flow_NL_DK_1\n")
    flow = zi.entsoe_flow("NL", "DK_1", 2019, fp.hourly_index(2019))
    assert len(flow) == 8760
    assert flow.isna().all()
    assert flow.dtype == float


def test_neso_dates_since_2025():
    dates = zi._neso_dates(pd.Series(["2025-01-02", "02-JAN-2024", "02-Jan-23"]))
    assert dates.tolist() == [pd.Timestamp("2025-01-02"), pd.Timestamp("2024-01-02"), pd.Timestamp("2023-01-02")]


def test_uk_auction_price_is_the_amount_that_gives_the_revenue():
    line = "10 Jan  2,759,000  £37.02  4,760,500  21  15  £102,138,180"
    rows = carbon_script.uk_auctions_of([line], 2024)
    assert rows == [{"auction_date": pd.Timestamp("2024-01-10"), "clearing_price_gbp_per_t": 37.02}]


class FakeClient:
    """Answers with constant hourly values; remembers which zones were asked."""

    def __init__(self):
        self.asked = []

    def query_crossborder_flows(self, a, b, start, end):
        self.asked.append((a, b, start, end))
        if "NO_2" in (a, b):
            raise NoMatchingDataError
        return pd.Series(1.0, index=pd.date_range(start, end, freq="h", inclusive="left"))

    def query_unavailability_of_generation_units(self, zone, start, end):
        self.asked.append((zone, start, end))
        count = 3
        if end - start > pd.Timedelta(days=16) and zone == "FR":
            count = 5000    # cut by ENTSO-E
        table = pd.DataFrame({"mrid": [f"{start}{n}" for n in range(count)], "revision": 1,
                              "production_resource_id": ["11W", "14W", "17W"] * (count // 3) + ["11W"] * (count % 3)})
        table.index = pd.DatetimeIndex([start] * count, name="created_doc_time")
        return table


def test_germany_is_asked_as_a_country_or_old_zone_before_october_2018():
    start, end = pd.Timestamp("2018-01-01", tz="Europe/Brussels"), pd.Timestamp("2019-01-01", tz="Europe/Brussels")
    client = FakeClient()
    flow = entsoe_script.flow(client, "DE_LU", "CH", start, end)
    assert [(a, b) for a, b, _, _ in client.asked] == [("DE", "CH"), ("DE_LU", "CH")]
    assert len(flow) == 8760 and flow.index.is_unique
    client = FakeClient()
    entsoe_script.flow(client, "FR", "DE_LU", start, end)
    assert [(a, b) for a, b, _, _ in client.asked] == [("FR", "DE_AT_LU"), ("FR", "DE_LU")]
    with pytest.raises(NoMatchingDataError):
        entsoe_script.flow(FakeClient(), "DE_LU", "NO_2", start, end)


def test_outages_are_asked_by_month_in_halves_near_the_limit_and_without_austria():
    start, end = pd.Timestamp("2018-01-01", tz="Europe/Brussels"), pd.Timestamp("2019-01-01", tz="Europe/Brussels")
    client = FakeClient()
    table = entsoe_script.unavailability(client, "FR", start, end)
    assert len(client.asked) == 36            # 12 months, each cut, then in two halves
    assert len(table) == 24 * 3
    client = FakeClient()
    table = entsoe_script.unavailability(client, "DE_LU", start, end)
    assert [zone for zone, _, _ in client.asked] == ["DE_AT_LU"] * 9 + ["DE_LU"] * 3
    before = table[table.index < entsoe_script.DE_LU_FROM]
    assert not before["production_resource_id"].str.startswith("14").any()


def write_unit_files(folder, year, last_hour):
    """ENTSO-E files with Drogenbos at 100 MW (in two series) and Flemalle at 0 MW."""
    hours = pd.date_range(f"{year}-01-01", last_hour, freq="h", tz="Europe/Brussels").tz_convert("UTC")
    names = ["DROGENBOS GT1", "DROGENBOS ST", "Flémalle CCGT"]
    columns = pd.MultiIndex.from_tuples([(name, "Fossil Gas", "Actual Aggregated") for name in names])
    table = pd.DataFrame([[60.0, 40.0, 0.0]] * len(hours), index=hours, columns=columns)
    table.to_csv(folder / f"entsoe_be_{year}_generation_per_plant.csv")
    pd.DataFrame({"eic": ["22WDROGEN0000863"] * 2, "production_type": "Fossil Gas", "capacity_mw": 465.0}).to_csv(
        folder / f"entsoe_be_{year}_capacity_per_unit.csv")
    return len(hours)


def test_year_after_the_table_takes_its_units_from_the_entsoe_file(tmp_path, monkeypatch):
    monkeypatch.setattr(be, "DATA", tmp_path)
    monkeypatch.setattr(dm, "DATA", tmp_path)
    last = max(be.YEARS)
    write_unit_files(tmp_path, last + 1, f"{last + 1}-02-01")
    units = be.load_units(last + 1)
    assert units["unit"].tolist() == ["DROGENBOS TGV"]
    assert units["ef_basis"].tolist() == [f"measured {last} (ETS {last + 1} blank)"]
    assert units["ef_g_per_kwh"].tolist() == units[f"ef_measured_{last}"].tolist()


def test_capacity_comes_from_the_entsoe_list(tmp_path, monkeypatch):
    monkeypatch.setattr(dm, "DATA", tmp_path)
    write_unit_files(tmp_path, 2023, "2023-01-02")
    capacity = dm.unit_capacity(2023, be.load_units(2023))
    assert capacity["DROGENBOS TGV"] == 465.0
    assert np.isnan(capacity["T-power Beringen"])


def test_table_gets_a_year_only_once_it_is_over(tmp_path, monkeypatch):
    before = pd.read_csv(be.UNITS_CSV, dtype=str, keep_default_na=False)
    table = tmp_path / "be_units.csv"
    before.to_csv(table, index=False)
    monkeypatch.setattr(units_script, "ROOT", tmp_path)
    monkeypatch.setattr(units_script, "DATA", tmp_path)
    monkeypatch.setattr(units_script, "UNITS_CSV", table)
    monkeypatch.setattr(units_script, "registry_emissions", lambda years: {"VLE08": {2030: 1000.0}})
    write_unit_files(tmp_path, 2030, "2030-12-30 23:00")
    units_script.main([])
    pd.testing.assert_frame_equal(pd.read_csv(table, dtype=str, keep_default_na=False), before)
    count = write_unit_files(tmp_path, 2030, "2030-12-31 23:00")
    units_script.main([])
    after = pd.read_csv(table, dtype=str, keep_default_na=False)
    row = after.set_index("unit").loc["DROGENBOS TGV"]
    assert float(row["gen_mwh_2030"]) == 100.0 * count
    assert row["ets_t_2030"] == "1000"
    pd.testing.assert_frame_equal(after[before.columns], before)


def sources_until(monkeypatch, end, neso_end, plants_end=None):
    """Every source of hours_with_data has values up to `end`, British demand up to `neso_end`,
    the Belgian plants up to `plants_end` (`end` when not given)."""
    if plants_end is None:
        plants_end = end
    last_hour = pd.Timestamp(plants_end, tz="Europe/Brussels").tz_convert("UTC")
    monkeypatch.setattr(dm, "last_plant_hour", lambda year: last_hour)
    def series(index, last):
        values = pd.Series(1.0, index=index)
        values[index > pd.Timestamp(last, tz="Europe/Brussels")] = np.nan
        return values
    monkeypatch.setattr(zi, "gb_fuelhh", lambda year, index: (series(index, end).to_frame(), 0, 0))
    monkeypatch.setattr(zi, "gb_neso", lambda year, index: series(index, neso_end).to_frame("nd"))
    monkeypatch.setattr(zi, "entsoe_load", lambda zone, year, index: (series(index, end), 0))
    monkeypatch.setattr(zi, "entsoe_generation", lambda zone, year, index: (series(index, end).to_frame(), {}, 0))
    monkeypatch.setattr(zi, "entsoe_flow", lambda a, b, year, index: series(index, end))


@pytest.mark.parametrize("year", [2020, 2040])
def test_incomplete_year_stops_at_the_last_full_day_in_any_year(year, monkeypatch):
    sources_until(monkeypatch, f"{year}-12-16 13:00", f"{year}-11-26 01:00")
    idx, source = pin.hours_with_data(year)
    assert idx[-1].tz_convert("Europe/Brussels") == pd.Timestamp(f"{year}-11-25 23:00", tz="Europe/Brussels")
    table = pin.note_stop(notes.table(f"{year}-01-01", f"{year}-11-25"), year, idx, source)
    assert table["warning"].tolist() == [
        f"The run stops on 25 Nov {year}: British demand (NESO) has no full day after it."]


def test_year_stops_where_the_belgian_plant_file_stops(monkeypatch):
    sources_until(monkeypatch, "2026-12-16 13:00", "2026-12-16 13:00", plants_end="2026-12-12 23:00")
    idx, source = pin.hours_with_data(2026)
    assert idx[-1].tz_convert("Europe/Brussels") == pd.Timestamp("2026-12-12 23:00", tz="Europe/Brussels")
    assert source == "output per Belgian plant (ENTSO-E)"


def test_normal_pause_at_the_end_of_a_run_is_no_warning():
    days = pd.date_range("2026-01-01", "2026-12-31", freq="D")
    fp.note_held(pd.Series(1.0, index=days), pd.Timestamp("2026-06-12"), 21, "auction", "price")
    assert len(notes.table("2026-01-01", "2026-06-14")) == 0
    assert len(notes.table("2026-01-01", "2026-07-03")) == 0
    assert notes.table("2026-01-01", "2026-07-04")["first_day"].tolist() == ["2026-06-13"]


def test_unfinished_month_of_british_notices_is_recognised(tmp_path):
    path = tmp_path / "month.jsonl"
    month = pd.Period("2026-12", "M")
    path.write_text("")
    assert gb_script.month_complete(path, month)
    path.write_text('{"publishTime": "2026-12-15T10:00:00Z"}\n{"publishTime": "2026-12-16T00:03:41Z"}\n')
    assert not gb_script.month_complete(path, month)
    path.write_text('{"publishTime": "2026-12-31T00:01:00Z"}\n')
    assert gb_script.month_complete(path, month)


def test_british_generation_without_data_is_not_saved(tmp_path, monkeypatch):
    def answer(url, out, params, check, timeout):
        check(b"[]")
    monkeypatch.setattr(gb_script, "fetch", answer)
    with pytest.raises(ValueError, match="only 0 half-hours"):
        gb_script.fuelhh(pd.Timestamp.now().year + 1)


def test_missing_year_of_eu_auctions_is_an_error(tmp_path, monkeypatch):
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("report-2017-data.xls", "x")
    monkeypatch.setattr(carbon_script, "RAW", tmp_path)
    (tmp_path / "carbon").mkdir()
    monkeypatch.setattr(carbon_script, "eex_archive_url", lambda: "https://example.org/archive.zip")
    monkeypatch.setattr(carbon_script, "fetch", lambda url, out, check, note: archive)
    with pytest.raises(ValueError, match="no report of 2018"):
        carbon_script.eu_report_files()


def test_complete_year_keeps_all_hours_without_a_warning(monkeypatch):
    sources_until(monkeypatch, "2023-12-31 23:00", "2023-12-31 23:00")
    idx, source = pin.hours_with_data(2023)
    assert len(idx) == 8760
    assert len(pin.note_stop(notes.table("2023-01-01", "2023-12-31"), 2023, idx, source)) == 0


def test_year_without_data_does_not_run(tmp_path, monkeypatch):
    monkeypatch.setattr(zi, "GB_RAW", tmp_path)
    with pytest.raises(pin.NoData, match="2040 cannot be built, a file is missing"):
        pin.hours_with_data(2040)
    sources_until(monkeypatch, "2040-01-01 05:00", "2040-01-01 05:00")
    with pytest.raises(pin.NoData, match="no full day"):
        pin.hours_with_data(2040)


def test_monthly_prices_are_held_to_the_end_of_the_run_year(tmp_path):
    path = tmp_path / "usd.csv"
    path.write_text("TIME_PERIOD,OBS_VALUE\n2030-01,1.1\n2030-02,1.2\n")
    rate = fp.usd_per_eur_monthly(2031, path)
    assert str(rate.index[-1]) == "2031-12"
    assert rate.iloc[-1] == 1.2
    assert "using the last value, of February 2030" in notes.table("2031-01-01", "2031-12-31")["warning"].iloc[0]


def test_number_of_uk_auctions_is_read_from_the_report():
    lines = ["another success. All 25 auctions held for the", "  2025 scheme year cleared", "Saw all 25 auctions clear"]
    assert carbon_script.stated_count(lines) == 25
    assert carbon_script.stated_count(["Auctions occurred fortnightly"]) is None
    with pytest.raises(ValueError):
        carbon_script.stated_count(["All 25 auctions", "All 24 auctions"])


def test_report_on_two_years_is_split_at_the_last_headings():
    lines = ["Scheme year 2021", "summary", "Scheme year 2022", "summary",
             "Scheme year 2021", "table 1", "Scheme year 2022", "table 2"]
    parts = carbon_script.scheme_years(lines, (2021, 2022))
    assert parts == {2021: ["Scheme year 2021", "table 1"], 2022: ["Scheme year 2022", "table 2"]}
    assert carbon_script.scheme_years(["table"], (2023,)) == {2023: ["table"]}
    with pytest.raises(ValueError):
        carbon_script.scheme_years(lines[:2], (2021, 2022))
