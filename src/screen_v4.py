"""Real-data screen, protocol v4 (PROTOCOL_rd_v4.md).

Differences from screen_offgrid.py (v3), nothing else changed:
  * Rdatasets pinned to commit 1dcc2bf5 (30 Oct 2026).
  * Per series a fixed 20% holdout (seed = SHA-256 of the series name) that the screen never sees; the screen runs
    on the remaining 80% (development set) with 5 inner 2/3 : 1/3 splits.
  * Controls by rule: Nottingham (named) plus the two best-fitting screen negatives.
  * Trend check: gain_3 with only lines w >= 3 freed (reported, not used for selection).
Writes screen_v4.csv (all series) and selection_v4.json (selected series, controls, holdout indices).

Usage:  python screen_v4.py   (downloads into ./cache_v4)
"""
import hashlib, json, os, sys
import numpy as np
import pandas as pd
from scipy.optimize import minimize

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import screen_offgrid as S                               # noqa: E402

COMMIT = "1dcc2bf5f955cc1224a3e1307256e1fe86b68dae"
S.RD = f"https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/{COMMIT}"
S.CACHE = "cache_v4"
HOLDOUT_FRAC = 0.2
INNER_SEEDS = [0, 1, 2, 3, 4]
N_NEG = 2
CONTROL = "datasets/nottem"


def holdout_split(name, n):
    """Fixed holdout for a series: permutation seeded by SHA-256 of its name. Returns (dev, hold), sorted."""
    seed = int.from_bytes(hashlib.sha256(name.encode()).digest()[:8], "little")
    perm = np.random.default_rng(seed).permutation(n)
    k = int(round(HOLDOUT_FRAC * n))
    return np.sort(perm[k:]), np.sort(perm[:k])


def moved_fit(xtr, ytr, W, K, min_move):
    """S.moved_fit with the smallest movable grid line as a parameter (v3 uses min_move = 2)."""
    old = S.MIN_MOVE
    S.MIN_MOVE = min_move
    try:
        return S.moved_fit(xtr, ytr, W, K)
    finally:
        S.MIN_MOVE = old


def screen_dev(x, y):
    """The v3 screen applied to the development set (x, y) with inner splits."""
    n = len(y)
    ntr = 2 * n // 3
    Wcap = int((S.MAX_COEF_FRAC * ntr - 1) // 2)
    bands = sorted({min(W, Wcap) for W in S.BANDS if min(W, Wcap) >= 1})
    splits = []
    for s in INNER_SEEDS:
        perm = np.random.default_rng(s).permutation(n)
        splits.append((perm[:ntr], perm[ntr:]))
    out = {f"R2_grid_W{W}": [] for W in bands}
    for tr, te in splits:
        for W in bands:
            g = np.arange(1, W + 1, dtype=float)
            out[f"R2_grid_W{W}"].append(S.r2(y[te], S.basis(x[te], g) @ S.fit(x[tr], y[tr], g)))
    med = {k: float(np.median(v)) for k, v in out.items()}
    W = bands[0]
    if len(bands) > 1 and med[f"R2_grid_W{bands[1]}"] - med[f"R2_grid_W{bands[0]}"] >= S.BAND_GAIN:
        W = bands[1]
    r_grid = med[f"R2_grid_W{W}"]
    g = np.arange(1, W + 1, dtype=float)
    gains = {K: [] for K in S.KS}
    gain3_trend, offs, wtop = [], [], []
    for tr, te in splits:
        base = S.r2(y[te], S.basis(x[te], g) @ S.fit(x[tr], y[tr], g))
        for K in S.KS:
            fr, c, wfree, _ = moved_fit(x[tr], y[tr], W, K, S.MIN_MOVE)
            gains[K].append(S.r2(y[te], S.basis(x[te], fr) @ c) - base)
            if K == 1:
                offs.append(abs(wfree[0] - np.round(wfree[0])))
                wtop.append(wfree[0])
        fr, c, _, _ = moved_fit(x[tr], y[tr], W, 3, 3)
        gain3_trend.append(S.r2(y[te], S.basis(x[te], fr) @ c) - base)
    c = S.fit(x, y, g)
    xf = np.linspace(-np.pi, np.pi, 4096, endpoint=False)
    sup_fit = float(np.max(np.abs(S.basis(xf, g) @ c)))
    res = dict(n_dev=n, band_W=W, **{k: round(v, 4) for k, v in med.items()}, R2_grid=round(r_grid, 4),
               **{f"gain_{K}": round(float(np.median(v)), 4) for K, v in gains.items()},
               gain_3_trendcheck=round(float(np.median(gain3_trend)), 4),
               top_line=round(float(np.median(wtop)), 3), top_offset=round(float(np.median(offs)), 3),
               sup_fit=round(sup_fit, 3))
    res["top_pinned"] = bool(abs(res["top_line"] - S.FLOOR) < 0.02)
    res["pass"] = bool(r_grid >= S.MIN_R2 and res["gain_3"] >= S.DELTA_GAIN and sup_fit <= 1.0
                       and not res["top_pinned"])
    return res


def main():
    os.makedirs(S.CACHE, exist_ok=True)
    print(f"Rdatasets commit {COMMIT}; collecting candidates ...", flush=True)
    cands = S.rdatasets_candidates()
    rows, seen, holds = [], {}, {}
    for name, y in cands:
        w = S.preprocess(y)
        if w is None:
            rows.append({"series": name, "status": "skipped (short, NaN or constant)"})
            continue
        h = hashlib.sha1(np.round(w, 12).tobytes()).hexdigest()
        if h in seen:
            rows.append({"series": name, "status": f"duplicate of {seen[h]}"})
            continue
        seen[h] = name
        n = len(w)
        x = -np.pi + 2 * np.pi * np.arange(n) / n
        dev, hold = holdout_split(name, n)
        holds[name] = dict(n_window=n, holdout=hold.tolist())
        rows.append({"series": name, "status": "screened", "n_total": len(y), "n_window": n,
                     **screen_dev(x[dev], w[dev])})
        print(f"  {name}: done", flush=True)
    res = pd.DataFrame(rows)
    res.to_csv("screen_v4.csv", index=False)
    sc = res[res.status == "screened"].copy()
    passed = sc[sc["pass"].astype(bool)].sort_values("gain_3", ascending=False)
    selected = passed.series.head(S.MAX_SELECT).tolist()
    neg = sc[(~sc["pass"].astype(bool)) & (sc.R2_grid >= S.MIN_R2) & (sc.gain_3.abs() <= S.CONTROL_GAIN)
             & (~sc.top_pinned.astype(bool)) & (sc.series != CONTROL)].sort_values("R2_grid", ascending=False)
    negatives = neg.series.head(N_NEG).tolist()
    sel = dict(protocol="PROTOCOL_rd_v4.md", rdatasets_commit=COMMIT, selected=selected, control=CONTROL,
               screen_negatives=negatives,
               holdouts={k: v for k, v in holds.items() if k in selected + [CONTROL] + negatives})
    json.dump(sel, open("selection_v4.json", "w"), indent=1)
    cols = ["series", "n_window", "band_W", "R2_grid", "gain_1", "gain_2", "gain_3", "gain_3_trendcheck",
            "top_line", "top_offset", "sup_fit", "pass"]
    print(f"\nscreened {len(sc)} distinct series; {len(passed)} pass; median gain_3 {sc.gain_3.median():.4f}")
    print(sc.sort_values("gain_3", ascending=False)[cols].head(10).to_string(index=False))
    print(f"\nselected: {selected}\ncontrol: {CONTROL}\nscreen negatives: {negatives}")
    print(sc[sc.series.isin([CONTROL] + negatives)][cols].to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
