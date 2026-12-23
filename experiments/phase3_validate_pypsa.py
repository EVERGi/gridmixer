"""WP5 validation of the 5-zone PyPSA model: gate G2 (PLAN.md Phase 3 option (c);
thresholds frozen 17 Nov, temp_phase3_log.md 5.94-5.95; metrics price_signals/pypsa_validation.py).

    python -u -m experiments.phase3_validate_pypsa              # 2022 and 2023
    python -u -m experiments.phase3_validate_pypsa 2019 2024    # other years

Reads the model results of these years for the soft-cap default and the uncapped variant
(results/phase3/pypsa/{year}_d10_floor_cost-main_pmax-{cap7d_soft|main}_link-0.99_hourly.csv;
missing files are skipped) and data/pypsa_inputs/{year}/. Writes
results/phase3/pypsa_validation.csv (one row per year, variant, test item) and prints the
table and the G2 verdict per variant. Computes only; runs no model.
"""
import sys
from pathlib import Path

import pandas as pd

from price_signals import pypsa_validation as pv

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "phase3" / "pypsa"
VARIANTS = ("cap7d_soft", "main", "cap7d_soft_uc-be")   # + unit commitment step 1 (25 Nov)


def _read(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df.index = pd.to_datetime(df.index, utc=True)
    return df


def main(years):
    rows = []
    for year in years:
        d = ROOT / "data" / "pypsa_inputs" / str(year)
        bal, da, fl = _read(d / "balance.csv"), _read(d / "da_prices_observed.csv"), _read(d / "flows_observed.csv")
        for v in VARIANTS:
            base, _, uc = v.partition("_uc-")
            f = RES / f"{year}_d10_floor_cost-main_pmax-{base}_link-0.99{'_uc-' + uc if uc else ''}_hourly.csv"
            if not f.exists():
                print(f"missing {f.name}: skipped")
                continue
            for r in pv.evaluate(year, _read(f), bal, da, fl):
                rows.append({"variant": v, **r})
    table = pd.DataFrame(rows)
    out = ROOT / "results" / "phase3" / "pypsa_validation.csv"
    table.to_csv(out, index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500):
        show = table.assign(value=table["value"].round(2))
        print(show.pivot_table(index=["test", "item"], columns=["variant", "year"],
                               values="value", aggfunc="first").to_string())
        fails = table[table["pass"] == False]  # noqa: E712
        print("\nfailed tests:\n" + (fails[["variant", "year", "item", "value", "threshold"]].to_string(index=False)
                                     if len(fails) else "none"))
    print("\nG2 verdict per variant (all tests, all years):", pv.g2_verdict(table).to_dict())
    print(f"saved {out.relative_to(ROOT)}")


if __name__ == "__main__":
    years = [int(a) for a in sys.argv[1:]]
    if len(years) == 0:
        years = [2022, 2023]
    main(years)
