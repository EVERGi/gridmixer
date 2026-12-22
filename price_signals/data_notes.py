"""
Substitutes for missing input data, and the warnings that go with them.

Missing data does not stop a build: each gap takes a stated substitute, and the gap is
kept in NOTES. pypsa_inputs.build_year returns the notes of its period as the table
"data_notes" (saved next to the inputs, and copied next to the results by
experiments/phase3_run_pypsa.py), each with the warning to show with the results:
"No <what> from <day> to <day>, using <substitute> instead."

The rules (which substitute for which source) are in fuel_prices.py and pypsa_inputs.py.
"""
from __future__ import annotations

import pandas as pd

NOTES: list[dict] = []
COLUMNS = ["what", "first_day", "last_day", "substitute", "warning"]


def note_gap(what: str, days, substitute: str, normal_days: int = 0) -> None:
    """Keep each run of consecutive days of `days` as a period without `what`. A period of at
    most `normal_days` in the run is a normal pause: table() leaves it out."""
    days = pd.DatetimeIndex(sorted(set(days)))
    if len(days) == 0:
        return
    runs = []
    first = days[0]
    previous = days[0]
    for day in days[1:]:
        if (day - previous).days > 1:
            runs.append((first, previous))
            first = day
        previous = day
    runs.append((first, previous))
    for first, last in runs:
        entry = {"what": what, "first_day": first, "last_day": last, "substitute": substitute,
                 "normal_days": normal_days}
        if entry not in NOTES:
            NOTES.append(entry)


def table(start: str | pd.Timestamp, end: str | pd.Timestamp) -> pd.DataFrame:
    """The notes that fall in the days start..end. Periods of one source and substitute
    that overlap or touch (e.g. from the main prices and from a sensitivity) become one."""
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    periods = {}
    for entry in NOTES:
        if entry["last_day"] < start or entry["first_day"] > end:
            continue
        if (min(entry["last_day"], end) - entry["first_day"]).days + 1 <= entry["normal_days"]:
            continue
        key = (entry["what"], entry["substitute"])
        if key not in periods:
            periods[key] = []
        periods[key].append((max(entry["first_day"], start), min(entry["last_day"], end)))
    rows = []
    for (what, substitute), spans in periods.items():
        merged = []
        for first, last in sorted(spans):
            if len(merged) > 0 and first <= merged[-1][1] + pd.Timedelta(days=1):
                merged[-1] = (merged[-1][0], max(merged[-1][1], last))
            else:
                merged.append((first, last))
        for first, last in merged:
            warning = f"No {what} from {first:%d %b %Y} to {last:%d %b %Y}, using {substitute} instead."
            rows.append({"what": what, "first_day": f"{first:%Y-%m-%d}", "last_day": f"{last:%Y-%m-%d}",
                         "substitute": substitute, "warning": warning})
    return pd.DataFrame(rows, columns=COLUMNS)


def show(notes: pd.DataFrame) -> None:
    if len(notes) == 0:
        print("data notes: no substitutes used")
        return
    print(f"data notes ({len(notes)} warnings):")
    for warning in notes["warning"]:
        print(f"  {warning}")


# ---------------------------------------------------------------- filling
def fill_from(series: pd.Series, substitute: pd.Series, what: str, substitute_text: str) -> pd.Series:
    """Fill the empty days of a daily series from `substitute` (same index), noting them."""
    filled = series.index[series.isna().to_numpy() & substitute.notna().to_numpy()]
    note_gap(what, filled, substitute_text)
    return series.fillna(substitute)


def hold_last(series: pd.Series, what: str) -> pd.Series:
    """Fill the days after the last value of a daily series with that value, noting them."""
    known = series.dropna()
    if len(known) == 0:
        return series
    last_day = known.index[-1]
    after = series.index[series.index > last_day]
    note_gap(what, after, f"the last value, of {last_day:%d %b %Y}")
    out = series.copy()
    out[after] = known.iloc[-1]
    return out


def hold_first(series: pd.Series, what: str, max_days: int) -> pd.Series:
    """Fill at most `max_days` days before the first value of a daily series with that
    value, noting them."""
    known = series.dropna()
    if len(known) == 0:
        return series
    first_day = known.index[0]
    earliest = first_day - pd.Timedelta(days=max_days)
    before = series.index[(series.index < first_day) & (series.index >= earliest)]
    note_gap(what, before, f"the first value, of {first_day:%d %b %Y}")
    out = series.copy()
    out[before] = known.iloc[0]
    return out


def hold_last_month(series: pd.Series, what: str, until: pd.Period) -> pd.Series:
    """Extend a monthly series (PeriodIndex) to the month `until` with its last value,
    noting the added months."""
    known = series.dropna()
    last_month = known.index[-1]
    if last_month >= until:
        return series
    out = series.reindex(pd.period_range(series.index.min(), until, freq="M"))
    after = out.index[out.index > last_month]
    days = []
    for month in after:
        days.extend(pd.date_range(month.start_time, month.end_time.normalize(), freq="D"))
    note_gap(what, days, f"the last value, of {last_month.strftime('%B %Y')}")
    out[after] = known.iloc[-1]
    return out


def fill_from_other_week(data, what: str, tz: str):
    """Fill the missing hours of an hourly series or table (UTC index) with the same hours
    one week earlier or, when those are missing too, one week later, noting the days
    (local dates in `tz`). Gaps of more than two weeks stay partly empty."""
    if isinstance(data, pd.DataFrame):
        missing = data.isna().any(axis=1)
    else:
        missing = data.isna()
    if not missing.any():
        return data
    week = pd.Timedelta(days=7)
    earlier = data.shift(freq=week).reindex(data.index)
    later = data.shift(freq=-week).reindex(data.index)
    days = data.index[missing].tz_convert(tz).tz_localize(None).normalize()
    note_gap(what, days, "the same hours one week earlier or later")
    return data.fillna(earlier).fillna(later)
