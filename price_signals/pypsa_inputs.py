"""
Assemble the hourly inputs of the 5-zone PyPSA model for one year (PLAN.md Phase 3 option
(c), WP2 + WP3; design and decisions temp_phase3_log.md 5.81).

build_year(year) returns a dict of DataFrames (written by scripts/build_pypsa_inputs.py):
- balance        per zone and hour: load (incl. storage pumping), fixed generation,
                 observed dispatchable generation, modelled / boundary net imports, the
                 balance residual (data error) and net_load = what the zone's dispatchable
                 tranches plus its modelled links must serve:
                     net_load = load + residual - fixed_gen - boundary_net_import
                 fixed_renewable = the part of fixed_gen that may be curtailed (wind,
                 solar, run-of-river; GB incl. NESO embedded wind and solar);
                 (= observed dispatchable + observed modelled net import, so every
                 observed hour is a feasible dispatch);
- tranches       static tranche table (zone_fleets);
- p_max          hourly available MW per tranche: type availability (capacity - outages,
                 floored at the observed output, closures applied) x tranche share;
- p_max_nl_other_gas   sensitivity: as p_max, but NL gas availability minus the NL "Other"
                 output (all of "Other" taken as gas CHP already running; 5.85);
- p_max_cap7d    switch (5.89, 5.91): p_max capped by the highest observed output of the
                 type in the 7 days before 14:00 D-1 plus announced returns from outages
                 (capped_availability; BE merit units uncapped, as in option (a)); the model
                 uses it as a hard cap ("cap7d") or a soft cap ("cap7d_soft": the capacity
                 above the cap stays available as last resort, pypsa_model);
- p_min_floor    hourly must-run floor per tranche (lowest observed output of its type in
                 the 30 days before 14:00 D-1, x share; switch, decided at WP5 by
                 validation; BE merit units have none, as in option (a)). Both windows use
                 only data published by the day-ahead cutoff (5.89), so the backcast never
                 looks ahead;
- cost_main, cost_be_ttf, cost_uka_ccm   hourly marginal cost per tranche (main and the
                 two price sensitivities decided 16-17 Nov);
- links          static list of directed links; link_p_max hourly capacity per direction =
                 p99 of the hourly observed flow per month; flows_observed;
- prices         hourly fuel/carbon prices (main) and observed day-ahead prices (EUR/MWh,
                 GB = APX MID converted at the ECB rate) for validation;
- checks         long table (zone, item, value, unit, note) = the WP2 data checks;
- data_notes     one warning per period filled with a substitute (data_notes.py), to show
                 with the results; empty when every input came from its own source.

Any year from 2018 (first year with a TTF price); a year that is not complete stops at the
last full day that every source has (hours_with_data).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from price_signals import data_notes as notes
from price_signals import dispatch_model as dm
from price_signals import fuel_prices as fp
from price_signals import zone_inputs as zi
from price_signals import zone_fleets as zf

TZ = "Europe/Brussels"
# explicit closures not left to the outage data: avail = observed output from then on
CLOSURES = {("DE_LU", "Nuclear"): pd.Timestamp("2023-04-16 00:00", tz="Europe/Berlin")}
LINK_QUANTILE = 0.99
RESIDUAL_FLAG = 0.05   # flag a zone whose annual |mean residual| exceeds 5 % of its load
# fixed output the model may curtail (5.86/5.87: renewables only, as PyPSA-Eur); GB "Wind"
# = FUELHH WIND, NPSHYD is mapped to run-of-river; NESO embedded wind/solar added for GB
RENEWABLE_TYPES = ("Wind Onshore", "Wind Offshore", "Wind", "Solar", "Hydro Run-of-river and pondage")
NL_OTHER_AS_GAS = ("NL", "Fossil Gas")   # p_max sensitivity, temp_phase3_log.md 5.85
# trailing windows (5.89): known at the day-ahead cutoff 14:00 D-1 (Brussels)
CUTOFF_HOUR = 14
CAP_DAYS = 7
FLOOR_DAYS = 30
MIN_HISTORY_H = 24   # floor: fewer observed hours before the cutoff -> no floor that day
CAP_MIN_HISTORY_H = CAP_DAYS * 24   # cap: full 7-day window required, else no cap (5.92/5.93:
                                    # a partial window over the New Year holiday set a far too low cap)


def trailing_daily(s: pd.Series, how: str, days: int, history: pd.Series | None = None,
                   cutoff_hour: int = CUTOFF_HOUR, min_hours: int = MIN_HISTORY_H) -> pd.Series:
    """For every hour of s (Brussels delivery day D): max or min of the observed series over
    the `days` x 24 h ending at cutoff_hour:00 on D-1 (Brussels), that hour excluded.
    Uses only data before the cutoff, so it can be computed at the day-ahead gate.
    `history` = the previous year's observed series (if available), prepended for the first
    days. NaN where fewer than `min_hours` observed hours lie in the window (edge rule:
    callers then apply no cap / no floor)."""
    full = s if history is None else pd.concat([history[history.index < s.index[0]], s])
    roll = full.sort_index().rolling(f"{days * 24}h", closed="left", min_periods=min_hours)
    stat = roll.max() if how == "max" else roll.min()
    day = pd.DatetimeIndex(s.index.tz_convert(TZ).tz_localize(None).normalize())
    cut = (day - pd.Timedelta(days=1) + pd.Timedelta(hours=cutoff_hour)).tz_localize(TZ).tz_convert("UTC")
    return pd.Series(stat.reindex(cut).to_numpy(float), index=s.index)


def previous_year(loader):
    """The previous year's observed table if its files exist, else None (edge rule)."""
    try:
        return loader()
    except FileNotFoundError:
        return None


def monthly_broadcast(s: pd.Series, how: str, q: float | None = None) -> pd.Series:
    """Per Brussels month statistic of an hourly series, broadcast back to the hours."""
    m = s.index.tz_convert(TZ).tz_localize(None).to_period("M")
    g = s.groupby(m)
    stat = g.quantile(q) if how == "quantile" else getattr(g, how)()
    return pd.Series(m.map(stat).to_numpy(float), index=s.index)


def announced_availability(cap: float, lost: pd.Series, observed: pd.Series) -> pd.Series:
    """max(capacity, observed max) - announced outages, within [0, cap] (not floored)."""
    cap_eff = max(float(cap), float(observed.max()))
    return (cap_eff - lost.clip(lower=0)).clip(lower=0, upper=cap_eff)


def capped_availability(avail: pd.Series, announced: pd.Series, observed: pd.Series,
                        history: pd.Series | None = None) -> tuple[pd.Series, pd.Series]:
    """Trailing cap (5.89, 5.91): min(availability, M + R) with
    M = highest observed output in the 7 days before 14:00 D-1, and
    R = announced returns = how far today's announced availability exceeds its highest value
        in the same window (capacity back from outages; outages are published in advance).
    Days without a full 7-day window of observed output (edge rule): no cap. Returns (capped, R)."""
    mx = trailing_daily(observed, "max", CAP_DAYS, history, min_hours=CAP_MIN_HISTORY_H)
    ref = trailing_daily(announced, "max", CAP_DAYS, min_hours=1)
    ret = (announced - ref).clip(lower=0).fillna(0.0)
    return np.minimum(avail, (mx + ret).fillna(np.inf)), ret


def type_availability(cap: float, lost: pd.Series, observed: pd.Series) -> tuple[pd.Series, int]:
    """max(capacity, observed max) - lost, within [0, cap], floored at observed output.
    Returns (availability, hours where the floor was binding)."""
    avail = announced_availability(cap, lost, observed)
    floor_binding = int((observed > avail + 1.0).sum())
    return np.maximum(avail, observed), floor_binding


class NoData(Exception):
    """A year that cannot be built, because its data are not there."""


def hours_with_data(year: int) -> tuple[pd.DatetimeIndex, str]:
    """The hours of `year` up to the last full day for which every source has data, and the
    name of the source that ends first."""
    idx = fp.hourly_index(year)
    ends = {}
    try:
        ends["British generation (Elexon)"] = zi.gb_fuelhh(year, idx)[0].iloc[:, 0].last_valid_index()
        ends["British demand (NESO)"] = zi.gb_neso(year, idx)["nd"].last_valid_index()
        for zone in ("BE", "FR", "NL", "DE_LU"):
            ends[f"load of {zone} (ENTSO-E)"] = zi.entsoe_load(zone, year, idx)[0].last_valid_index()
            generation = zi.entsoe_generation(zone, year, idx)[0].dropna(how="all")
            ends[f"generation of {zone} (ENTSO-E)"] = generation.last_valid_index()
        ends["output per Belgian plant (ENTSO-E)"] = dm.last_plant_hour(year)
        for a, b in zi.BORDERS:
            if "GB" in (a, b):
                continue    # gaps are filled from the British generation file
            both = pd.concat([zi.entsoe_flow(a, b, year, idx), zi.entsoe_flow(b, a, year, idx)], axis=1)
            ends[f"flow between {a} and {b} (ENTSO-E)"] = both.dropna(how="all").last_valid_index()
    except FileNotFoundError as error:
        raise NoData(f"{year} cannot be built, a file is missing: {error.filename or error}. "
                     f"Run the download scripts for {year} first (see README).") from error
    for name, end in ends.items():
        if pd.isna(end):
            raise NoData(f"{year} cannot be built: no {name} in {year}.")
    first_to_end = min(ends, key=ends.get)
    stop = (ends[first_to_end] + pd.Timedelta(hours=1)).tz_convert(TZ).normalize()
    idx = idx[idx < stop]
    if len(idx) == 0:
        raise NoData(f"{year} cannot be built: no full day of {first_to_end} in {year}.")
    return idx, first_to_end


def note_stop(table: pd.DataFrame, year: int, idx: pd.DatetimeIndex, source: str) -> pd.DataFrame:
    """The data notes, with a first line when the data stop before the end of the year."""
    last_day = idx[-1].tz_convert(TZ).tz_localize(None).normalize()
    if last_day == pd.Timestamp(f"{year}-12-31"):
        return table
    first_missing = last_day + pd.Timedelta(days=1)
    line = {"what": source, "first_day": f"{first_missing:%Y-%m-%d}", "last_day": f"{year}-12-31",
            "substitute": "none, the run stops",
            "warning": f"The run stops on {last_day:%d %b %Y}: {source} has no full day after it."}
    return pd.concat([pd.DataFrame([line]), table], ignore_index=True)


def note_units(units: pd.DataFrame, capacity: pd.Series, year: int) -> None:
    """Note the Belgian merit units whose emission rate or capacity in `year` is a
    substitute (units.load_units, dispatch_model.available_capacity)."""
    days = pd.date_range(f"{year}-01-01", f"{year}-12-31", freq="D")
    for _, unit in units.iterrows():
        if unit["ef_basis"] != f"measured {year}":
            if unit["ef_basis"].startswith("measured"):
                other_year = unit["ef_basis"].split()[1]
                substitute = f"its {other_year} rate ({unit['ef_g_per_kwh']:.0f} g/kWh)"
            else:
                substitute = f"the rate of its DIW efficiency ({unit['ef_g_per_kwh']:.0f} g/kWh)"
            notes.note_gap(f"verified CO2 emissions of {unit['unit']} (EU registry)", days, substitute)
        if pd.isna(capacity[unit["unit"]]):
            first = days[0]
            if pd.notna(unit["in_market_from"]):
                first = max(first, pd.Timestamp(unit["in_market_from"]).tz_convert(None).normalize())
            notes.note_gap(f"ENTSO-E capacity of {unit['unit']}", days[days >= first],
                           "its highest output of the year")


def build_year(year: int) -> dict[str, pd.DataFrame]:
    notes.NOTES.clear()
    idx, ends_first = hours_with_data(year)
    checks = []

    def chk(zone, item, value, unit="", note=""):
        checks.append({"zone": zone, "item": item, "value": value, "unit": unit, "note": note})

    # ---------------- GB raw (needed for GB and for filling GB-border flow gaps)
    fuelhh, n_fill, n_dup = zi.gb_fuelhh(year, idx)
    chk("GB", "fuelhh_filled_hours", n_fill, "h", "whole missing hours interpolated (<= 6 h)")
    chk("GB", "fuelhh_duplicate_rows", n_dup, "rows", "same (startTime, fuelType) twice; latest kept")
    int_cols = [c for c in fuelhh if c.startswith("INT")]
    unknown = set(int_cols) - set(zi.GB_INTERCONNECTORS)
    if unknown:
        raise ValueError(f"unmapped FUELHH interconnector columns {unknown}")
    gb_import = {z: fuelhh[[c for c in int_cols if zi.GB_INTERCONNECTORS[c] == z]].sum(axis=1)
                 for z in ("FR", "BE", "NL")}            # + = import into GB from z

    # ---------------- flows on modelled borders
    flows = {}
    for a, b in zi.BORDERS:
        measured = {(a, b): zi.entsoe_flow(a, b, year, idx), (b, a): zi.entsoe_flow(b, a, year, idx)}
        for x, y in ((a, b), (b, a)):
            s = measured[(x, y)]
            n_nan = int(s.isna().sum())
            if "GB" in (x, y) and n_nan:
                other = x if y == "GB" else y
                alt = gb_import[other].clip(lower=0) if y == "GB" else (-gb_import[other]).clip(lower=0)
                s = s.fillna(alt)
                chk(f"{x}->{y}", "flow_hours_filled_from_fuelhh", n_nan - int(s.isna().sum()), "h")
            s, n = zi.fill_short_gaps(s)
            chk(f"{x}->{y}", "flow_hours_interpolated", n, "h", "<= 6 h")
            # ENTSO-E leaves out the empty direction of some hours (Belgium-Germany, 2026)
            opposite = s.isna() & (measured[(y, x)] > 0)
            if opposite.any():
                s = s.mask(opposite, 0.0)
                chk(f"{x}->{y}", "flow_hours_zero_opposite_flow", int(opposite.sum()), "h")
            s = notes.fill_from_other_week(s, f"flow {x} to {y} (ENTSO-E)", TZ)
            if s.isna().any():
                raise ValueError(f"flow {x}->{y} {year}: {int(s.isna().sum())} hours still missing")
            flows[(x, y)] = s.clip(lower=0)
    flows_df = pd.DataFrame({f"{x}->{y}": s for (x, y), s in flows.items()})
    link_p_max = pd.DataFrame({k: monthly_broadcast(v, "quantile", LINK_QUANTILE) for k, v in flows_df.items()})
    links = pd.DataFrame([{"id": f"{x}->{y}", "from": x, "to": y} for (x, y) in flows])
    for k in flows_df:
        chk(k, "flow_twh", flows_df[k].sum() / 1e6, "TWh")
        chk(k, "link_p_max_mean_mw", link_p_max[k].mean(), "MW", f"p{int(LINK_QUANTILE * 100)} per month")

    def modelled_net_import(zone):
        tot = pd.Series(0.0, index=idx)
        for (x, y), s in flows.items():
            if y == zone:
                tot += s
            elif x == zone:
                tot -= s
        return tot

    # ---------------- prices
    prices = fp.hourly_prices(year).loc[idx]
    _, be_src = fp.daily_gas_eur_gcv([year])
    for lab, n in be_src.value_counts().items():
        chk("BE", f"ztp_days_{lab or 'empty'}", int(n), "days", "source of the BE gas price per gas day")

    balance, tranches, p_max, p_min, p_max_nl_other, p_max_cap = {}, [], {}, {}, {}, {}

    def cap_and_floor(zone, t, obs, avail, announced, hist):
        """Trailing 7-day cap with announced returns and 30-day min floor of one type (5.89, 5.91)."""
        h = hist[t] if hist is not None and t in hist else None
        capped, ret = capped_availability(avail, announced, obs, h)
        mx = trailing_daily(obs, "max", CAP_DAYS, h, min_hours=CAP_MIN_HISTORY_H)
        mn = trailing_daily(obs, "min", FLOOR_DAYS, h)
        floor = mn.fillna(0.0).clip(lower=0)
        chk(zone, f"cap7d_announced_returns_mean_mw|{t}", ret.mean(), "MW",
            f"hours with returns > 0: {int((ret > 1.0).sum())}")
        chk(zone, f"cap7d_mean_mw|{t}", capped.mean(), "MW", f"main p_max mean {avail.mean():.0f} MW")
        chk(zone, f"cap7d_hours_observed_above_cap|{t}", int((obs > capped + 1.0).sum()), "h",
            "observed output above the trailing cap")
        chk(zone, f"trailing_no_history_days|{t}", int(mx.isna().sum() // 24), "days",
            "no cap (edge rule: full 7-day window required)" + ("" if h is not None else "; previous year not available"))
        chk(zone, f"floor_mean_mw|{t}", floor.mean(), "MW", "trailing 30-day min (must-run switch)")
        return capped, floor

    def dispatchable_types(zone, gen):
        """The dispatchable types with output and with plants that year. Output left after the
        last plant closed (GB coal, 100 MWh in 2025) stays fixed at the observed value."""
        produced = [t for t in zi.DISPATCHABLE if t in gen and gen[t].max() > 0]
        types = zf.types_with_plants(zone, year, produced)
        for t in produced:
            if t not in types:
                chk(zone, f"fixed_no_plants_left|{t}", gen[t].sum() / 1e6, "TWh", "not dispatchable: no plant in powerplantmatching")
        return types

    # ---------------- BE: option (a)
    from price_signals.units import load_units
    units = load_units(year, method="measured")
    merit = units[units["role"] == "merit"].reset_index(drop=True)
    be_capacity = dm.unit_capacity(year, merit)
    note_units(merit, be_capacity, year)
    be_unit_gen = dm.load_unit_generation(year, merit).reindex(idx)
    if be_unit_gen.isna().any().any():
        chk("BE", "merit_unit_gen_missing_hours", int(be_unit_gen.isna().any(axis=1).sum()), "h", "set to 0")
        be_unit_gen = be_unit_gen.fillna(0.0)
    be_avail = dm.available_capacity(merit, be_unit_gen, dm.load_outages(year), be_capacity)
    tr_be = zf.be_merit_tranches(merit)
    tranches.append(tr_be)
    for tid, u in zip(tr_be["id"], merit["unit"]):
        p_max[tid] = be_avail[u]
        p_max_nl_other[tid] = be_avail[u]
        p_max_cap[tid] = be_avail[u]
        p_min[tid] = pd.Series(0.0, index=idx)

    # ---------------- zones from ENTSO-E
    for zone in ("BE", "FR", "NL", "DE_LU"):
        gen, cons, n_gen = zi.entsoe_generation(zone, year, idx)
        load, n_load = zi.entsoe_load(zone, year, idx)
        chk(zone, "generation_filled_hours", n_gen, "h")
        chk(zone, "load_filled_hours", n_load, "h")
        gen = notes.fill_from_other_week(gen, f"generation of {zone} (ENTSO-E)", TZ)
        load = notes.fill_from_other_week(load, f"load of {zone} (ENTSO-E)", TZ)
        for t in cons:
            if cons[t].sum() > 0:
                chk(zone, f"consumption_twh|{t}", cons[t].sum() / 1e6, "TWh", "counted as load")
        if gen.isna().any().any() or load.isna().any():
            raise ValueError(f"{zone} {year}: generation/load gaps longer than {zi.MAX_GAP_H} h")
        boundary = pd.Series(0.0, index=idx)
        for nb in zi.ENTSOE_NEIGHBOURS[zone]:
            if nb in zi.ZONES:
                continue
            fin = zi.fill_short_gaps(zi.entsoe_flow(nb, zone, year, idx))[0]
            fout = zi.fill_short_gaps(zi.entsoe_flow(zone, nb, year, idx))[0]
            empty = int((fin.isna() & fout.isna()).sum())
            if empty > 0:
                chk(f"{zone}-{nb}", "boundary_flow_hours_without_data", empty, "h", "counted as 0")
            boundary += fin.fillna(0.0) - fout.fillna(0.0)
        if zone == "BE":
            disp_obs = be_unit_gen.sum(axis=1)
        else:
            types = dispatchable_types(zone, gen)
            disp = gen[types]
            disp_obs = disp.sum(axis=1)
            cap = zi.entsoe_capacity(zone, year)
            lost = zi.lost_mw_by(zi.entsoe_outages(zone, year), "plant_type", idx)
            tr = zf.zone_tranches(zone, year, types)
            tranches.append(tr)
            prev = previous_year(lambda: zi.entsoe_generation(zone, year - 1, fp.hourly_index(year - 1))[0])
            for t in types:
                lt = lost[t] if t in lost else pd.Series(0.0, index=idx)
                avail, nb_floor = type_availability(cap.get(t, 0.0), lt, disp[t])
                announced = announced_availability(cap.get(t, 0.0), lt, disp[t])
                if (zone, t) in CLOSURES:
                    after = idx >= CLOSURES[(zone, t)]
                    avail[after] = disp[t][after]
                    announced[after] = 0.0
                    chk(zone, f"closure|{t}", str(CLOSURES[(zone, t)]), "", "availability = observed after")
                capped, floor = cap_and_floor(zone, t, disp[t], avail, announced, prev)
                chk(zone, f"capacity_mw|{t}", cap.get(t, np.nan), "MW", "ENTSO-E 14.1.A")
                chk(zone, f"observed_max_mw|{t}", disp[t].max(), "MW")
                chk(zone, f"mean_lost_mw|{t}", lt.mean(), "MW", "announced outages")
                chk(zone, f"mean_avail_mw|{t}", avail.mean(), "MW")
                chk(zone, f"hours_observed_above_cap_minus_outages|{t}", nb_floor, "h", "availability floored at observed")
                if (zone, t) == NL_OTHER_AS_GAS:
                    # sensitivity (user, 17 Nov, 5.85): all of NL "Other" taken as gas CHP
                    # already running -> NL gas availability minus "Other" output, floored
                    # at observed gas
                    other = gen["Other"] if "Other" in gen else pd.Series(0.0, index=idx)
                    avail_alt = np.maximum((avail - other).clip(lower=0), disp[t])
                    chk(zone, f"sens_nl_other_gas_mean_avail_mw|{t}", avail_alt.mean(), "MW",
                        f"main {avail.mean():.0f} MW; 'Other' mean {other.mean():.0f} MW")
                else:
                    avail_alt = avail
                for r in tr[tr["entsoe_type"] == t].itertuples(index=False):
                    p_max[r.id] = avail * r.share
                    p_max_nl_other[r.id] = avail_alt * r.share
                    p_max_cap[r.id] = capped * r.share
                    p_min[r.id] = floor * r.share
                    chk(zone, f"tranche_share|{r.id}", r.share, "", f"eta {r.eta:.3f}, mean year {r.mean_year}")
                cov = tr[tr["entsoe_type"] == t].iloc[0]
                chk(zone, f"ppm_coverage|{t}", cov.ppm_mw_dated / max(cov.ppm_mw_dated + cov.ppm_mw_undated, 1e-9),
                    "", "share of powerplantmatching MW with a commissioning year")
        load_mw = load + cons.sum(axis=1)
        fixed = gen.sum(axis=1) - (disp_obs if zone != "BE" else be_unit_gen.sum(axis=1))
        ren = gen[[c for c in RENEWABLE_TYPES if c in gen]].sum(axis=1)
        balance[zone] = _balance(load_mw, fixed, disp_obs, modelled_net_import(zone), boundary, ren)

    # ---------------- GB
    neso = zi.gb_neso(year, idx)
    gb_types = [c for c in fuelhh if not c.startswith("INT")]
    unmapped = set(gb_types) - set(zi.GB_FUELHH_TYPES)
    if unmapped:
        raise ValueError(f"unmapped FUELHH fuel types {unmapped}")
    gb_gen = fuelhh[gb_types].T.groupby(lambda c: zi.GB_FUELHH_TYPES[c]).sum().T
    gb_disp_types = dispatchable_types("GB", gb_gen)
    # the notices download_gb.py fetches for this year (next year's correct some of them),
    # whatever other years are on disk
    notices = zi.gb_remit((year - 1, year, year + 1))
    units_gb = zi.gb_units(notices, year)
    segs = zi.gb_remit_segments(notices[notices["affectedUnit"].isin(units_gb["unit"])])
    lost_gb = zi.lost_mw_by(segs, "plant_type", idx)
    cap_gb = units_gb.groupby("plant_type")["capacity_mw"].sum()
    tr_gb = zf.zone_tranches("GB", year, gb_disp_types)
    tranches.append(tr_gb)
    ppm_gb = zf.ppm_units("GB", year)

    def gb_prev():
        f = zi.gb_fuelhh(year - 1, fp.hourly_index(year - 1))[0]
        f = f[[c for c in f if not c.startswith("INT")]]
        return f.T.groupby(lambda c: zi.GB_FUELHH_TYPES[c]).sum().T
    prev_gb = previous_year(gb_prev)
    for t in gb_disp_types:
        lt = lost_gb[t] if t in lost_gb else pd.Series(0.0, index=idx)
        avail, nb_floor = type_availability(cap_gb.get(t, 0.0), lt, gb_gen[t])
        announced = announced_availability(cap_gb.get(t, 0.0), lt, gb_gen[t])
        capped, floor = cap_and_floor("GB", t, gb_gen[t], avail, announced, prev_gb)
        chk("GB", f"capacity_mw|{t}", cap_gb.get(t, np.nan), "MW",
            f"REMIT unit list ({int((units_gb['plant_type'] == t).sum())} units)")
        chk("GB", f"ppm_capacity_mw|{t}", ppm_gb.loc[ppm_gb["entsoe_type"] == t, "Capacity"].sum(), "MW",
            "powerplantmatching GB without NI, for comparison")
        chk("GB", f"observed_max_mw|{t}", gb_gen[t].max(), "MW")
        chk("GB", f"mean_lost_mw|{t}", lt.mean(), "MW", "REMIT")
        chk("GB", f"mean_avail_mw|{t}", avail.mean(), "MW")
        chk("GB", f"hours_observed_above_cap_minus_outages|{t}", nb_floor, "h", "availability floored at observed")
        for r in tr_gb[tr_gb["entsoe_type"] == t].itertuples(index=False):
            p_max[r.id] = avail * r.share
            p_max_nl_other[r.id] = avail * r.share
            p_max_cap[r.id] = capped * r.share
            p_min[r.id] = floor * r.share
            chk("GB", f"tranche_share|{r.id}", r.share, "", f"eta {r.eta:.3f}, mean year {r.mean_year}")
    gb_boundary = fuelhh[[c for c in int_cols if zi.GB_INTERCONNECTORS[c] is None]].sum(axis=1)
    gb_load = neso["nd"] + neso["embedded_wind"] + neso["embedded_solar"] + neso["pumping"]
    gb_disp = gb_gen[gb_disp_types].sum(axis=1)
    gb_fixed = gb_gen.sum(axis=1) - gb_disp + neso["embedded_wind"] + neso["embedded_solar"]
    gb_ren = (gb_gen[[c for c in RENEWABLE_TYPES if c in gb_gen]].sum(axis=1)
              + neso["embedded_wind"] + neso["embedded_solar"])
    balance["GB"] = _balance(gb_load, gb_fixed, gb_disp, modelled_net_import("GB"), gb_boundary, gb_ren)
    for z in ("FR", "BE", "NL"):
        ent = flows[(z, "GB")] - flows[("GB", z)]
        chk(f"{z}-GB", "fuelhh_vs_entsoe_net_import_twh_diff", (gb_import[z] - ent).sum() / 1e6, "TWh",
            "Elexon FUELHH minus ENTSO-E, net into GB")

    # ---------------- balance checks
    for z, b in balance.items():
        r, l = b["residual"], b["load"]
        chk(z, "residual_mean_mw", r.mean(), "MW", "+ = data show more supply than load")
        chk(z, "residual_mean_pct_of_load", 100 * r.mean() / l.mean(), "%",
            "FLAG" if abs(r.mean()) > RESIDUAL_FLAG * l.mean() else "")
        chk(z, "residual_abs_p99_mw", r.abs().quantile(0.99), "MW")
        chk(z, "net_load_min_mw", b["net_load"].min(), "MW")

    tr_all = pd.concat(tranches, ignore_index=True)
    p_max_df = pd.DataFrame(p_max)[tr_all["id"]]
    p_min_df = pd.DataFrame(p_min)[tr_all["id"]]
    p_max_nl_df = pd.DataFrame(p_max_nl_other)[tr_all["id"]]
    p_max_cap_df = pd.DataFrame(p_max_cap)[tr_all["id"]]
    cost = {"cost_main": zf.marginal_cost(tr_all, prices),
            "cost_be_ttf": zf.marginal_cost(tr_all, fp.hourly_prices(year, be_gas="ttf").loc[idx]),
            "cost_uka_ccm": zf.marginal_cost(tr_all, fp.hourly_prices(year, uk_carbon="ccm_monthly").loc[idx])}

    da = pd.DataFrame({z: zi.day_ahead_price(z, year, idx) for z in ("BE", "FR", "NL", "DE_LU")})
    da["GB"] = zi.gb_mid_price_gbp(year, idx) / prices["fx_gbp_per_eur"]
    bal = pd.concat({z: b for z, b in balance.items()}, axis=1)
    bal.columns = [f"{z}|{c}" for z, c in bal.columns]
    return {"balance": bal, "tranches": tr_all, "p_max": p_max_df, "p_max_nl_other_gas": p_max_nl_df,
            "p_max_cap7d": p_max_cap_df, "p_min_floor": p_min_df,
            **cost, "links": links, "link_p_max": link_p_max, "flows_observed": flows_df,
            "prices": prices, "da_prices_observed": da, "checks": pd.DataFrame(checks),
            "data_notes": note_stop(notes.table(f"{year - 1}-12-31", f"{idx[-1].tz_convert(TZ):%Y-%m-%d}"),
                                    year, idx, ends_first)}


def _balance(load, fixed, disp_obs, modelled_net, boundary, fixed_renewable) -> pd.DataFrame:
    residual = fixed + disp_obs + modelled_net + boundary - load
    net_load = load + residual - fixed - boundary
    return pd.DataFrame({"load": load, "fixed_gen": fixed, "dispatchable_observed": disp_obs,
                         "modelled_net_import": modelled_net, "boundary_net_import": boundary,
                         "residual": residual, "net_load": net_load,
                         "fixed_renewable": fixed_renewable})
