"""Analysis for protocol v4 (PROTOCOL_rd_v4.md, Section 6).

Independent unit: the resample. Paired differences (same resample and ansatz seed) are averaged over seeds, giving one
value per resample. Primary: minimal circuit, warm - fixed > 0 for each selected series (one-sided sign test over the
resample means, Holm over the selected series). Secondary: all other comparisons (Holm over all of them).
Also: the minimum detectable warm - cold difference (paired t, 80% power, 5% two-sided) and least-squares references.

Usage:  python analyze_rd_v4.py [results_dir] [--amend1]
"""
import os, sys
import numpy as np
import pandas as pd
from scipy.stats import binom, t as tdist

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rdexps_v4 as RV                                    # noqa: E402

COMPARISONS = [("warm", "fixed"), ("cold", "fixed"), ("warm", "cold")]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def sign_test_greater(v):
    v = np.asarray(v, float)
    v = v[v != 0]
    k = int((v > 0).sum())
    return float(binom.sf(k - 1, len(v), 0.5)) if len(v) else np.nan


def mde(v, alpha=0.05, power=0.8):
    v = np.asarray(v, float)
    n = len(v)
    if n < 2:
        return np.nan
    return float((tdist.ppf(1 - alpha / 2, n - 1) + tdist.ppf(power, n - 1)) * v.std(ddof=1) / np.sqrt(n))


def main(res_dir=RV.RES):
    files = [f for f in os.listdir(res_dir) if f.endswith(".csv")]
    res = pd.concat([pd.read_csv(os.path.join(res_dir, f)) for f in files], ignore_index=True)
    sel = RV.load_selection()
    role = {s: "selected" for s in sel["selected"]}
    role[sel["control"]] = "named control"
    role.update({s: "screen negative" for s in sel["screen_negatives"]})

    summary = (res.groupby(["series", "config", "arm"])
               .agg(r2_median=("r2", "median"), r2_mean=("r2", "mean"), r2_train=("r2_train", "median"),
                    alpha_move=("alpha_move", "median"), runs=("r2", "size")).round(4).reset_index())
    rows = []
    for (s, cfg), d in res.groupby(["series", "config"]):
        p = d.pivot_table(index=["resample", "theta_seed"], columns="arm", values="r2")
        for a, b in COMPARISONS:
            if a not in p or b not in p:
                continue
            diff = (p[a] - p[b]).dropna()
            per_res = diff.groupby(level="resample").mean()
            primary = role.get(s) == "selected" and cfg == "minimal" and (a, b) == ("warm", "fixed")
            rows.append(dict(series=s, role=role.get(s, "?"), config=cfg, comparison=f"{a} - {b}",
                             primary=primary, n_resamples=len(per_res),
                             positive_resamples=int((per_res > 0).sum()),
                             mean=per_res.mean(), median=per_res.median(), lo=per_res.min(), hi=per_res.max(),
                             p_sign=sign_test_greater(per_res),
                             mde=mde(per_res) if (a, b) == ("warm", "cold") else np.nan))
    tests = pd.DataFrame(rows)
    for flag in (True, False):
        m = tests.primary == flag
        if m.any():
            tests.loc[m, "p_holm"] = holm(tests.loc[m, "p_sign"].fillna(1.0))

    ls_rows = []
    for s in sorted(res.series.unique()):
        x, y = RV.R3.load_series(s)
        dev, hold = RV.dev_hold(sel, s, len(y))
        c, wfree, w0 = RV.classical(x, y, dev, hold)
        ls_rows.append(dict(series=s, role=role.get(s, "?"), LS_grid=c.R2_grid.median(), LS_moved=c.R2_moved.median(),
                            LS_gain=(c.R2_moved - c.R2_grid).median(),
                            freed_from=np.round(w0, 2).tolist(), freed_to=np.round(wfree, 2).tolist()))
    ls = pd.DataFrame(ls_rows)

    pd.set_option("display.width", 220)
    print("Held-out R^2 per series, configuration and arm\n", summary.to_string(index=False))
    print("\nPaired differences, resample means (primary rows first)\n",
          tests.sort_values(["primary", "series"], ascending=[False, True]).round(4).to_string(index=False))
    print("\nLeast-squares references on the holdout\n", ls.round(4).to_string(index=False))
    summary.to_csv(os.path.join(res_dir, "summary_v4.csv"), index=False)
    tests.to_csv(os.path.join(res_dir, "tests_v4.csv"), index=False)
    ls.to_csv(os.path.join(res_dir, "ls_v4.csv"), index=False)


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--amend1" in sys.argv:                 # amendment 1: resamples 5-24 (LS references on the same resamples)
        RV.configure(RESAMPLES=20, FIRST_RESAMPLE=5)
    main(args[0] if args else ("results_rd_v4a" if "--amend1" in sys.argv else RV.RES))
