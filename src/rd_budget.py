"""Exploratory (not part of the protocol): is the real-data gain of training the prefactors one of training budget?

The confirmatory runs (amendment 1, resamples 5-24, minimal circuit) compare the arms at an equal budget of 7000 steps.
On synthetic targets with many lines (Section 6.1), the fixed grid trained longer closes much of its gap. This module
reruns the fixed arm (and optionally the warm arm) on the same resamples, splits and ansatz seeds with `factor` times the
joint budget: 2000 + 5000 * factor steps for every arm, as in p2exps.p2_11_budget (factor 3: 17000, factor 10: 52000).

    python src/rd_budget.py 3            # fixed arm at 3x, all seven series   (run from results/realdata)
    python src/rd_budget.py 3 warm       # warm arm at 3x as well (optional)

Results: results/realdata/results_rd_v4a_budget_x{factor}/{series}__minimal.csv (one file per series and arm set).
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import binomtest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rdexps_v4 as RV                                    # noqa: E402


def run(factor, arms=("fixed",), quick=False):
    """Same resamples (5-24), splits and theta seeds as the confirmatory runs; only the number of joint steps changes.
    quick: tiny budgets, one series, two resamples, into *_quick (a smoke test)."""
    sel = RV.load_selection()
    if quick:
        RV.configure(RESAMPLES=2, FIRST_RESAMPLE=5, STEPS=60 * factor, WARM=20, THETA_SEEDS=1)
    else:
        RV.configure(RESAMPLES=20, FIRST_RESAMPLE=5, STEPS=5000 * factor, WARM=2000, THETA_SEEDS=3)
    base = f"results_rd_v4a_budget_x{factor}" + ("_quick" if quick else "")
    names = RV.all_series(sel)[:1] if quick else RV.all_series(sel)
    for arm in arms:
        RV.RES = os.path.join(base, arm)
        for nm in names:
            RV.run_series(nm, "minimal", sel, arms=(arm,))
    RV.configure(STEPS=5000, WARM=2000, THETA_SEEDS=3)


def load(factor, arm):
    d = os.path.join(f"results_rd_v4a_budget_x{factor}", arm)
    fs = sorted(f for f in os.listdir(d) if f.endswith("__minimal.csv")) if os.path.isdir(d) else []
    return pd.concat([pd.read_csv(os.path.join(d, f)) for f in fs], ignore_index=True) if fs else None


def table(factors=(3, 10)):
    """Paired over resamples (mean over the three ansatz seeds), against the confirmatory runs at 1x."""
    A = pd.concat([pd.read_csv(os.path.join("results_rd_v4a", f)) for f in sorted(os.listdir("results_rd_v4a"))
                   if f.endswith("__minimal.csv")], ignore_index=True).assign(factor=1)
    parts = [A]
    for f in factors:
        for arm in ("fixed", "warm"):
            B = load(f, arm)
            if B is not None:
                parts.append(B.assign(factor=f))
    D = pd.concat(parts, ignore_index=True)
    M = D.groupby(["series", "arm", "factor", "resample"]).r2.mean().unstack(["arm", "factor"])
    rows = []
    for s, g in M.groupby(level="series"):
        row = dict(series=s.split("/")[-1])
        for col in g.columns:
            row[f"{col[0]} {col[1]}x"] = g[col].median()
        for f in factors:
            for a, b in ((("warm", 1), ("fixed", f)), (("warm", f), ("fixed", f))):
                if a in g.columns and b in g.columns:
                    dlt = (g[a] - g[b]).dropna()
                    if len(dlt):
                        row[f"{a[0]} {a[1]}x - {b[0]} {b[1]}x"] = dlt.mean()
                        row[f"  >0 ({a[1]}x vs {b[1]}x)"] = f"{int((dlt > 0).sum())}/{len(dlt)}"
                        row[f"  p ({a[1]}x vs {b[1]}x)"] = binomtest(int((dlt > 0).sum()), len(dlt), 0.5,
                                                                    alternative="greater").pvalue
        rows.append(row)
    return pd.DataFrame(rows).set_index("series")


if __name__ == "__main__":
    f = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    arms = ("fixed", "warm") if "warm" in sys.argv[2:] else ("fixed",)
    run(f, arms, quick="--quick" in sys.argv)
    if "--quick" in sys.argv:
        sys.exit(0)
    with pd.option_context("display.width", 250, "display.max_columns", 40):
        print(table((f,)).round(4).to_string())
