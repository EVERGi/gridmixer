"""Run the 5-zone PyPSA model for one year and one setting (PLAN.md Phase 3 (c), WP4).

    python -u -m experiments.phase3_run_pypsa 2022
    python -u -m experiments.phase3_run_pypsa 2023 --no-floor
    python -u -m experiments.phase3_run_pypsa 2022 --cost be_ttf | uka_ccm
    python -u -m experiments.phase3_run_pypsa 2022 --p-max main | nl_other_gas | cap7d   (default cap7d_soft: soft trailing cap, 5.93;
                                                                     main = no cap)
    python -u -m experiments.phase3_run_pypsa 2022 --link-q 0.95 | max
    python -u -m experiments.phase3_run_pypsa 2022 --delta 50 | 100 | -10

Needs data/pypsa_inputs/{year}/ (scripts/build_pypsa_inputs.py). Writes
results/phase3/pypsa/{year}_{setting}_hourly.csv (MEF, response by zone and fuel, prices,
flows, CO2, curtailment, slack) and ..._dispatch.parquet (base MW per generator), and
prints a short summary with first plausibility numbers (formal validation = WP5), then the
warnings of the inputs, also saved as {year}_data_notes.csv next to the results.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd

from price_signals import data_notes
from price_signals import pypsa_model as pm

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "phase3" / "pypsa"


def summary(res: pm.PypsaResult) -> None:
    h = res.hourly
    year = res.year
    mef = h["mef_g_per_kwh"]
    print(f"\nMEF g/kWh: mean {mef.mean():.0f}, median {mef.median():.0f}, p5 {mef.quantile(0.05):.0f}, "
          f"p95 {mef.quantile(0.95):.0f}; NaN (slack responds) {int(mef.isna().sum())} h")
    print(f"hours with load shedding {int((h['shedding_mw'] > 1e-3).sum())}, with dump {int((h['dump_mw'] > 1e-3).sum())}")
    if h["above_cap_mw"].gt(1e-3).any():
        print(f"soft cap: hours using capacity above the cap {int((h['above_cap_mw'] > 1e-3).sum())}, "
              f"energy {h['above_cap_mw'].sum() / 1e6:.2f} TWh, max {h['above_cap_mw'].max():.0f} MW")
    print("marginal zone share of hours:", (h["marginal_zone"].value_counts(normalize=True) * 100).round(1).to_dict())
    resp = h[[c for c in h if c.startswith("resp_")]].mean().sort_values(ascending=False)
    print("mean response per MW of extra BE demand (zone_fuel):", resp[resp.abs() > 0.01].round(3).to_dict())
    print("model CO2 Mt (dispatchable only):", {z: round(h[f"co2_t_{z}"].sum() / 1e6, 1) for z in pm.ZONES})
    print("curtailment TWh:", {z: round(h[f"curtailed_mw_{z}"].sum() / 1e6, 2) for z in pm.ZONES})
    d = ROOT / "data" / "pypsa_inputs" / str(year)
    da = pd.read_csv(d / "da_prices_observed.csv", index_col=0)
    da.index = pd.to_datetime(da.index, utc=True)
    ok = (h["shedding_mw"] < 1e-3) & (h["dump_mw"] < 1e-3)   # slack hours price at +/-1e5
    print("price model vs observed (MAE EUR/MWh, Spearman):", {
        z: (round(float((h.loc[ok, f"price_{z}"] - da.loc[h.index[ok], z]).abs().mean()), 1),
            round(float(h.loc[ok, f"price_{z}"].corr(da.loc[h.index[ok], z], method="spearman")), 2))
        for z in pm.ZONES})
    ok2 = ok & (h["above_cap_mw"] < 1e-3)
    if ok2.sum() < ok.sum():
        print(f"  same, without the {int(ok.sum() - ok2.sum())} soft-cap hours:", {
            z: (round(float((h.loc[ok2, f"price_{z}"] - da.loc[h.index[ok2], z]).abs().mean()), 1),
                round(float(h.loc[ok2, f"price_{z}"].corr(da.loc[h.index[ok2], z], method="spearman")), 2))
            for z in pm.ZONES})
    fl = pd.read_csv(d / "flows_observed.csv", index_col=0)
    fl.index = pd.to_datetime(fl.index, utc=True)
    out = {}
    for a, b in pm.BORDERS:
        obs = fl[f"{a}->{b}"] - fl[f"{b}->{a}"]
        mod = h[f"flow_{a}-{b}"]
        out[f"{a}-{b}"] = (round(float(obs.loc[h.index].corr(mod)), 2),
                           round(float((np.sign(obs.loc[h.index].round(0)) == np.sign(mod.round(0))).mean() * 100), 0),
                           round(float(mod.sum() / 1e6), 1), round(float(obs.loc[h.index].sum() / 1e6), 1))
    print("net flow a->b (corr, % same sign, model TWh, observed TWh):", out)
    tr = pd.read_csv(d / "tranches.csv").set_index("id")
    disp = res.dispatch[[c for c in res.dispatch if c.removesuffix(pm.ABOVE) in tr.index]]
    base = disp.columns.str.removesuffix(pm.ABOVE)
    twh = (disp.sum() / 1e6).groupby([tr.loc[base, "zone"].to_numpy(), tr.loc[base, "fuel"].to_numpy()]).sum()
    print("model generation TWh (zone, fuel):", {f"{z}_{f}": round(v, 1) for (z, f), v in twh.items() if v > 0.5})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("year", type=int)
    ap.add_argument("--delta", type=float, default=10.0)
    ap.add_argument("--no-floor", action="store_true")
    ap.add_argument("--cost", default="main", choices=["main", "be_ttf", "uka_ccm"])
    ap.add_argument("--p-max", default="cap7d_soft", choices=["cap7d_soft", "main", "nl_other_gas", "cap7d"])
    ap.add_argument("--link-q", default="0.99", choices=["0.99", "0.95", "max"])
    ap.add_argument("--fix-links", nargs="?", const="all", default=None, choices=["all", "be", "other", "gb"],
                    help="links at observed flows: all (bare flag), be = only the BE borders, other = only the rest, "
                         "gb = the 3 GB links (explicit auctions)")
    ap.add_argument("--np-box", default=None, choices=["be"],
                    help="item 6: BE Core net position within JAO's flow-based min/max (data/raw/jao/minmax_np_YEAR.csv)")
    ap.add_argument("--maxbex", action="store_true",
                    help="item 6: Core AC border limits = min(monthly p99, hourly JAO MaxBex) (data/raw/jao/maxbex_YEAR.csv)")
    ap.add_argument("--fr-nuclear-observed", action="store_true",
                    help="item 6 diagnostic: FR nuclear capped at its observed output")
    ap.add_argument("--forecast", nargs="?", const="all", default=None, choices=["all", "be"],
                    help="item 5: inputs as known at 14:00 D-1 (data/pypsa_inputs_forecast/YEAR, main cost, trailing link "
                         "limits); be = only BE forecast, other zones actual (decomposition)")
    ap.add_argument("--uc", default=None, choices=["be"],
                    help="linearised unit commitment (ENTSO-E PEMMDB parameters): be = the 10 BE merit units")
    ap.add_argument("--anchor", default=None, choices=["be_nom", "be_nom_cong"],
                    help="30 Nov: BE links at Elia's day-ahead nominations (ods020) in the base solve; the +delta may be "
                         "imported only over borders with room (equal observed DA price; GB headroom), at most delta; be_nom_cong = "
                         "fix only the borders congested in reality (prices differ; GB always), free where prices were equal")
    ap.add_argument("--anchor-source", default="ods020", choices=["ods020", "dayahead_market", "dayahead_market_gbfree"],
                    help="30 Nov (plan A3): anchor flows from Elia ods020 nominations (backcast, default) or the ENTSO-E "
                         "day-ahead market result (day-ahead model; tag suffix _dam)")
    a = ap.parse_args()
    link_q = a.link_q if a.link_q == "max" else float(a.link_q)
    t0 = time.time()
    fix = a.fix_links if a.fix_links not in (None, "all") else (a.fix_links == "all")
    if a.forecast:
        if a.fix_links or a.np_box or a.maxbex or a.fr_nuclear_observed or a.cost != "main" or a.link_q != "0.99":
            ap.error("--forecast runs the main setting only (no diagnostics / sensitivities on top)")
        if a.anchor and a.anchor_source == "ods020":
            ap.error("--forecast with --anchor needs --anchor-source dayahead_market (ods020 closes 14:30 D-1)")
        inp = pm.load_forecast_inputs(a.year, a.p_max, a.forecast)
    else:
        inp = pm.load_inputs(a.year, a.cost, a.p_max, link_q, a.fr_nuclear_observed, a.np_box, a.maxbex)
    months = pm.months_of(inp["demand"].index)
    chunks = []
    res = None
    for i, m in enumerate(months, 1):
        r = pm.run_year(a.year, delta_mw=a.delta, floor=not a.no_floor, cost=a.cost, p_max=a.p_max,
                        link_q=link_q, fix_links=fix, inp=inp, months=[m], uc=a.uc,
                        fr_nuclear_observed=a.fr_nuclear_observed, np_box=a.np_box, maxbex=a.maxbex,
                        forecast=(True if a.forecast == "all" else a.forecast) or False, anchor=a.anchor,
                        anchor_source=a.anchor_source)
        chunks.append(r)
        print(f"  month {i}/{len(months)} solved ({time.time() - t0:.0f} s)", flush=True)
    res = pm.PypsaResult(a.year, chunks[0].settings, pd.concat([c.hourly for c in chunks]),
                         pd.concat([c.dispatch for c in chunks]))
    tag = pm.variant_tag(res.settings)
    OUT.mkdir(parents=True, exist_ok=True)
    res.hourly.to_csv(OUT / f"{a.year}_{tag}_hourly.csv")
    res.dispatch.to_parquet(OUT / f"{a.year}_{tag}_dispatch.parquet")
    print(f"saved results/phase3/pypsa/{a.year}_{tag}_hourly.csv (+ _dispatch.parquet)")
    summary(res)
    notes_file = pm.INPUTS / str(a.year) / "data_notes.csv"
    if notes_file.exists():
        notes = pd.read_csv(notes_file)
        notes.to_csv(OUT / f"{a.year}_data_notes.csv", index=False)
        print()
        data_notes.show(notes)
    else:
        print(f"\nno {notes_file.name} with these inputs: rebuild them to see which data are substitutes")
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
