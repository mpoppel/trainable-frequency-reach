"""Real-data circuit runs, protocol v4 (PROTOCOL_rd_v4.md).

Same circuits, arms and budgets as rdexps.py (v3). Differences:
  * Series, controls and holdouts come from selection_v4.json (written by screen_v4.py).
  * Training data: 5 resamples, each a random 3/4 of the development set (seeds 0-4); 3 ansatz seeds each.
  * Evaluation: held-out R^2 on the fixed holdout of the series (never seen by the screen).
  * Least-squares references (grid 1..40, grid with three lines freed) on the same resamples, scored on the holdout.
Results are cached per (series, configuration) in RES; columns `resample`, `theta_seed`.
"""
import json, os, sys, time
import numpy as np
import pandas as pd
import jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen_v4 as SV                                    # noqa: E402  (pins Rdatasets, cache_v4)
import rdexps as R3                                       # noqa: E402  (CONFIGS, load_series)
from p2core import LayeredCircuit, train_runs, make_eval, r2, nearest_lines   # noqa: E402

S = SV.S
RES = "results_rd_v4"
CFG = dict(STEPS=5000, WARM=2000, THETA_SEEDS=3, LR=1e-3, RESAMPLES=5, FIRST_RESAMPLE=0, TRAIN_FRAC=0.75)
SELECTION = "selection_v4.json"


def configure(**kw):
    CFG.update(kw)


def load_selection(path=SELECTION):
    return json.load(open(path))


def dev_hold(sel, name, n):
    hold = np.asarray(sel["holdouts"][name]["holdout"], dtype=int)
    assert sel["holdouts"][name]["n_window"] == n, f"{name}: window length changed"
    dev = np.setdiff1d(np.arange(n), hold)
    return dev, hold


def resamples(dev):
    k = int(round(CFG["TRAIN_FRAC"] * len(dev)))
    out = []
    for r in range(CFG["FIRST_RESAMPLE"], CFG["FIRST_RESAMPLE"] + CFG["RESAMPLES"]):
        perm = np.random.default_rng(r).permutation(len(dev))
        out.append(np.sort(dev[perm[:k]]))
    return out


def classical(x, y, dev, hold, W=40, K=3):
    """Least-squares references per resample, scored on the holdout, and the freed lines fitted on the dev set."""
    rows = []
    g = np.arange(1, W + 1, dtype=float)
    for r, tr in enumerate(resamples(dev)):
        c = S.fit(x[tr], y[tr], g)
        fr, cm, _, _ = S.moved_fit(x[tr], y[tr], W, K)
        rows.append(dict(resample=CFG["FIRST_RESAMPLE"] + r, R2_grid=S.r2(y[hold], S.basis(x[hold], g) @ c),
                         R2_moved=S.r2(y[hold], S.basis(x[hold], fr) @ cm)))
    _, _, wfree, w0 = S.moved_fit(x[dev], y[dev], W, K)
    return pd.DataFrame(rows), np.asarray(wfree), np.asarray(w0)


def run_series(name, config, sel, arms=("fixed", "cold", "warm"), W=40):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"{name.replace('/', '__')}__{config}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    t0 = time.time()
    x, y = R3.load_series(name)
    dev, hold = dev_hold(sel, name, len(y))
    trs = resamples(dev)
    cf = R3.CONFIGS[config]
    n, L = cf["n"], cf["L"]
    circ = LayeredCircuit(n, L)
    ev = make_eval(circ)
    _, wfree, _ = classical(x, y, dev, hold, W)
    runs = [(CFG["FIRST_RESAMPLE"] + r, ts) for r in range(len(trs)) for ts in range(CFG["THETA_SEEDS"])]
    R = len(runs)
    Y = np.tile(y, (R, 1))
    splits = [(trs[r - CFG["FIRST_RESAMPLE"]], hold) for r, _ in runs]
    seeds = [100 * r + ts for r, ts in runs]
    rows = []
    for arm in arms:
        a0 = np.tile(np.asarray(cf["alpha"], float).reshape(L, n), (R, 1, 1))
        if arm != "fixed" and L > 1:      # tiny jitter between repeated copies, as in v3
            a0[:, 1:, :] *= 1.002
        res = train_runs(circ, x, Y, splits, a0, seeds, warmup=CFG["WARM"] if arm == "warm" else 0,
                         steps=CFG["STEPS"] + (CFG["WARM"] if arm in ("fixed", "cold") else 0),   # equal budget
                         train_alpha=arm != "fixed", lr=CFG["LR"])
        F = np.asarray(ev(jnp.asarray(x), jnp.asarray(res["alpha"]), jnp.asarray(res["th"])))
        for i, (r, ts) in enumerate(runs):
            tr = trs[r - CFG["FIRST_RESAMPLE"]]
            g_start, _, _ = nearest_lines(res["alpha_start"][i].ravel(), wfree)
            g_end, _, _ = nearest_lines(res["alpha"][i].ravel(), wfree)
            rows.append(dict(series=name, config=config, arm=arm, resample=r, theta_seed=ts,
                             E=n * L, theta_params=(L + 1) * circ.np_,
                             r2=r2(y[hold], F[i, hold]), r2_train=r2(y[tr], F[i, tr]),
                             n_train=len(tr), n_hold=len(hold),
                             alpha_move=float(np.max(np.abs(res["alpha"][i] - res["alpha_start"][i]))),
                             **{f"gap_start_{j}": float(v) for j, v in enumerate(g_start)},
                             **{f"gap_end_{j}": float(v) for j, v in enumerate(g_end)},
                             **{f"line_{j}": float(v) for j, v in enumerate(wfree)}))
    df = pd.DataFrame(rows)
    df.to_csv(path, index=False)
    print(f"  [{name} / {config}] {R} runs x {len(arms)} arms in {time.time() - t0:.0f}s", flush=True)
    return df


def all_series(sel):
    return sel["selected"] + [sel["control"]] + sel["screen_negatives"]


if __name__ == "__main__":
    quick = "--quick" in sys.argv
    if quick:
        RES = "results_rd_v4_quick"
        configure(STEPS=60, WARM=20, THETA_SEEDS=1, RESAMPLES=2)
    amend = "--amend1" in sys.argv          # amendment 1 (PROTOCOL_rd_v4_amendment1.md): fresh resamples 5-24, minimal only
    if amend:
        RES = "results_rd_v4a_quick" if quick else "results_rd_v4a"
        configure(RESAMPLES=2 if quick else 20, FIRST_RESAMPLE=5)
    sel = load_selection()
    names = all_series(sel)[:1] if quick else all_series(sel)
    for nm in names:
        for cfg in (["minimal"] if (quick or amend) else list(R3.CONFIGS)):
            run_series(nm, cfg, sel)
    print("done; results in", RES)
