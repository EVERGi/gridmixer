"""Price files that scripts/download_carbon_and_energymap.py builds: no network needed."""
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd
import pytest

from price_signals import fuel_prices as fp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import download_carbon_and_energymap as script  # noqa: E402


def test_uk_auction_rows_are_read_and_other_lines_left_out():
    lines = [
        "Auction date      UKAs auctioned     Clearing price     Revenue",
        "  19 May           6,052,000          £43.99             £266,227,480",
        "  2 Jun            6,052,000          £45.05             £272,642,600",
        "  Total           12,104,000                             £538,870,080",
    ]
    rows = script.uk_auctions_of(lines, 2021)
    assert len(rows) == 2
    assert rows[0]["auction_date"] == pd.Timestamp("2021-05-19")
    assert rows[0]["clearing_price_gbp_per_t"] == 43.99


def energymap_table():
    """TTF at 100 and ZTP at 103 every day before 8 Dec 2022, ZTP at 105 on 12 Dec 2022
    with an index of 120 for the next day, then an index of 90 on every business day."""
    rows = []
    for day in pd.date_range("2022-11-20", "2022-12-07", freq="D"):
        rows.append((day, fp.DA, "TTF", 100.0, None))
        rows.append((day, fp.DA, "ZTP", 103.0, None))
    rows.append((pd.Timestamp("2022-12-12"), fp.DA, "TTF", 100.0, None))
    rows.append((pd.Timestamp("2022-12-12"), fp.DA, "ZTP", 105.0, 120.0))
    for day in pd.date_range("2022-12-13", "2023-01-31", freq="B"):
        products = [fp.DA]
        if day.day_of_week == 4:
            products.append(fp.WE)
        for product in products:
            rows.append((day, product, "TTF", 100.0, None))
            rows.append((day, product, "ZTP", 105.0, 90.0))
    columns = ["date", "commodity_type", "hub_name", "last_price", "end_of_day_index"]
    return pd.DataFrame(rows, columns=columns)


def test_egsi_day_is_rebuilt_from_the_index_and_else_from_ttf_plus_spread():
    ttf = pd.Series(50.0, index=pd.date_range("2022-11-01", "2023-02-28", freq="D"))
    table = fp.rebuild_egsi_day(energymap_table(), ttf).set_index("Delivery Day")
    assert len(table) == 47                                  # 8 Dec 2022 - 23 Jan 2023
    assert table.loc["2022-12-13", "Value"] == 120.0
    assert table.loc["2022-12-13", "Source"] == "eex_eod_index"
    # spread 3 on 7 Dec and 5 on 13 Dec: 3 + 2/6 on 8 Dec
    assert table.loc["2022-12-08", "Value"] == pytest.approx(53.333, abs=1e-3)
    assert table.loc["2022-12-08", "Source"] == "ttf_plus_interpolated_spread"


def test_rebuilt_egsi_day_needs_the_ttf_price():
    ttf = pd.Series(50.0, index=pd.date_range("2022-12-10", "2023-02-28", freq="D"))
    with pytest.raises(ValueError, match="08 Dec 2022"):
        fp.rebuild_egsi_day(energymap_table(), ttf)


def test_energy_map_is_not_called_without_a_key_nor_twice_a_day(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(script.requests, "get", lambda *args, **kwargs: calls.append(args))
    monkeypatch.setattr(script, "ENERGYMAP_LOG", tmp_path / "calls.log")
    monkeypatch.delenv("ENERGYMAP_TOKEN", raising=False)
    with pytest.raises(ValueError, match="ENERGYMAP_TOKEN"):
        script.energymap()
    monkeypatch.setenv("ENERGYMAP_TOKEN", "a key")
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    script.ENERGYMAP_LOG.write_text(f"{now} status 200 bytes 10\n")
    with pytest.raises(ValueError, match="already made today"):
        script.energymap()
    assert len(calls) == 0
