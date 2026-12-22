"""Rules that let the model run on other years than 2022 and 2023: made-up data, no network."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from entsoe.exceptions import NoMatchingDataError

from price_signals import data_notes as notes
from price_signals import fuel_prices as fp
from price_signals import zone_inputs as zi

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_carbon_and_energymap as carbon_script  # noqa: E402
import download_entsoe_neighbours as entsoe_script  # noqa: E402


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
