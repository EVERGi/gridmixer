"""Build the hourly inputs of the 5-zone PyPSA model (PLAN.md Phase 3 (c), WP2 + WP3).

    python scripts/build_pypsa_inputs.py 2023      # any year from 2018

Reads only local files (data/, data/raw/, data/prices/; nothing is downloaded) and writes
    data/pypsa_inputs/{year}/<name>.csv        (one file per table of
                                                 price_signals.pypsa_inputs.build_year)
    results/phase3/pypsa_inputs_check_{year}.csv   (the WP2 data checks)
Derived files are rebuilt on every run (deterministic from the raw files); writes are
atomic. Run from the repo root in the belgian_dwellings env. Takes a few minutes.
"""
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from price_signals import data_notes  # noqa: E402
from price_signals.pypsa_inputs import NoData, build_year  # noqa: E402


def save(df, path: Path, index: bool = True):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".partial")
    df.to_csv(tmp, index=index)
    tmp.replace(path)


def main(year: int):
    t0 = time.time()
    print(f"building PyPSA inputs for {year} ...", flush=True)
    try:
        out = build_year(year)
    except NoData as error:
        sys.exit(str(error))
    target = ROOT / "data" / "pypsa_inputs" / str(year)
    for name, df in out.items():
        if name == "checks":
            continue
        save(df, target / f"{name}.csv", index=name not in ("tranches", "links", "data_notes"))
        print(f"  saved {target / (name + '.csv')} {df.shape}")
    checks = out["checks"]
    save(checks, ROOT / "results" / "phase3" / f"pypsa_inputs_check_{year}.csv", index=False)
    print(f"  saved results/phase3/pypsa_inputs_check_{year}.csv ({len(checks)} rows)")
    flags = checks[checks["note"].astype(str).str.contains("FLAG")]
    res = checks[checks["item"].isin(["residual_mean_pct_of_load", "residual_abs_p99_mw"])]
    print("\nbalance residual per zone:")
    print(res.pivot(index="zone", columns="item", values="value").round(2).to_string())
    if len(flags):
        print("\nFLAGGED:")
        print(flags.to_string(index=False))
    print()
    data_notes.show(out["data_notes"])
    print(f"\ndone in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(int(sys.argv[1]))
