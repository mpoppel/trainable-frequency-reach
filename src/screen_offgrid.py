"""Pre-specified screen of real 1-D series for the trainable-frequency paper (TMLR revision).

Question (classical least squares only, no circuits): on the paper's domain, where one resolution step is one
frequency unit, does letting a few lines move off the integer grid improve the held-out fit? That is the most a
trainable-prefactor model can gain over the fixed integer grid, which a ternary encoding of matching reach supplies.

Protocol (fixed before any run; change nothing after seeing results):
  source      every univariate, regularly sampled time series in Rdatasets (CSV columns rownames,time,value)
              with >= MIN_LEN observations; the extra series in EXTRA (none);
              and any CSV dropped into ./manual/ (one numeric column, or columns time,value)
  window      the last min(n, N_WINDOW) observations; skipped if it contains NaN or is constant
  inputs      x_k = -pi + 2 pi k / n_w   (the paper's convention; one resolution step = one frequency unit)
  target      affine trend removed, centred, scaled to max |y| = SUP
  split       interpolation split: a random 2/3 of the window trains, the rest tests; SPLIT_SEEDS splits;
              every number below is the median over splits
  band W      the integer grid 1..W of a ternary encoding with k = 3 (W = 13) or k = 4 (W = 40) qubits.
              The upper band is capped at the largest W with 2W+1 <= MAX_COEF_FRAC * n_train (otherwise the grid
              fit itself overfits); it is still reachable by k = 4. The band is the smaller one unless the
              larger improves test R^2 by >= BAND_GAIN.
  grid fit    least squares on 1, cos(w x), sin(w x) for all integers w = 1..W           -> R2_grid
  moved fit   the same, but the K strongest grid lines with w >= 2 (by fitted amplitude on the training points)
              get free frequencies, each confined to +-1 step around its integer (the reach of gradient
              transport) and kept >= 1.5: a "line" below ~2 cycles per record is trend, not a cycle;
              frequencies optimised by variable projection (amplitudes by least squares)  -> R2_moved(K), K = 1, 2, 3
  statistics  gain_K = R2_moved(K) - R2_grid   (what moving K lines can buy)
              offset of the strongest line = |w_free - nearest integer| after moving (0 = on the grid, 0.5 = worst)
              sup |f| of the grid fit on a fine grid (the circuit output is bounded by 1)
  pass        R2_grid >= MIN_R2  and  gain_3 >= DELTA_GAIN  and  sup |f| <= 1  and  the strongest freed
              line is not pinned at the lower bound FLOOR (a pinned line is absorbing trend, not a cycle)
  control     Nottingham (datasets/nottem: 20 whole years, so its yearly cycle lies exactly on the grid) is the
              negative control, provided R2_grid >= MIN_R2 and gain_3 <= CONTROL_GAIN. Otherwise: the series with
              the highest R2_grid among those with gain_3 <= CONTROL_GAIN, offset <= 0.1 and an unpinned top line
  selection   circuits run on ALL passing series; if more than MAX_SELECT pass, on the MAX_SELECT with the largest
              gain_3 (a classical quantity). Every screened series is listed in screening_offgrid.csv.

Revision history (no circuit results were used for either change):
  v2 (20 Oct 2026, after a first classical trial run): (a) the W = 40 band was allowed only if 2W+1 <= n_train/2,
     which excluded monthly series whose yearly cycle lies above 13 cycles per record (e.g. Nottingham, 20 cycles);
     relaxed to 2W+1 <= 0.6 n_train. (b) Freed lines could slide below one cycle per record and absorb residual
     trend, which made trending series (stock prices, gas demand) pass for the wrong reason; only lines w >= 2
     may move, and not below 1.5.
  v3 (20 Oct 2026, same classical trial): (c) series with a strong yearly cycle between 14 and ~37 cycles per record
     but too short for the full W = 40 grid (e.g. UK driver deaths, 16 cycles) were judged on W = 13 only; the
     upper band is now capped by the sample-size rule instead of being dropped. (d) Trending series still passed
     with their strongest line pinned at the floor; those no longer pass. (e) Nottingham named as the negative
     control in advance, as in the ICML screen.

Usage:  python screen_offgrid.py          (downloads into ./cache, writes screening_offgrid.csv)
Requirements: numpy, pandas, scipy. Network access to raw.githubusercontent.com.
For exact reproducibility set RD to the pinned Rdatasets commit used for the ICML screen.
"""
import hashlib, io, os, sys, time, urllib.request
import numpy as np
import pandas as pd
from scipy.optimize import minimize

# ---------------- pre-specified constants ----------------
N_WINDOW, MIN_LEN = 512, 120
SUP = 0.8
BANDS = (13, 40)
MAX_COEF_FRAC = 0.6
MIN_MOVE = 2          # only grid lines w >= MIN_MOVE may be freed
FLOOR = 1.5           # and they may not go below this frequency
BAND_GAIN = 0.02
KS = (1, 2, 3)
SPLIT_SEEDS = [0, 1, 2, 3, 4]
MIN_R2, DELTA_GAIN = 0.6, 0.01
CONTROL_GAIN = 0.003
MAX_SELECT = 4
RD = "https://raw.githubusercontent.com/vincentarelbundock/Rdatasets/master"
EXTRA = {}            # candidates from outside Rdatasets (none; a Melbourne temperature series was screened once and dropped)
CACHE, MANUAL = "cache", "manual"
# ----------------------------------------------------------


def _ssl_context():
    """Verify TLS against certifi's CA bundle if available (python.org builds on macOS ship without system CAs)."""
    import ssl
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


_SSL = _ssl_context()


def fetch(url, path, rng=None):
    if path is not None and os.path.exists(path) and rng is None:
        return open(path, "rb").read()
    req = urllib.request.Request(url, headers={"User-Agent": "screen/1.0", **({"Range": rng} if rng else {})})
    err = None
    for attempt in range(3):
        try:
            with urllib.request.urlopen(req, timeout=60, context=_SSL) as r:
                data = r.read()
            if rng is None:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                open(path, "wb").write(data)
            return data
        except Exception as ex:  # noqa: BLE001
            err = ex
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"download failed: {url} ({err})")


def rdatasets_candidates():
    idx = pd.read_csv(io.BytesIO(fetch(f"{RD}/datasets.csv", os.path.join(CACHE, "datasets.csv"))))
    idx = idx[(idx.Rows >= MIN_LEN) & (idx.Cols <= 3)]
    out = []
    for _, row in idx.iterrows():
        rel = row.CSV.split("/csv/", 1)[1]
        url = f"{RD}/csv/{rel}"
        try:
            head = fetch(url, None, rng="bytes=0-200").decode("utf-8", "replace").splitlines()[0]
        except RuntimeError:
            continue
        cols = [c.strip('"') for c in head.split(",")]
        if cols == ["rownames", "time", "value"]:
            df = pd.read_csv(io.BytesIO(fetch(url, os.path.join(CACHE, rel))))
            out.append((f"{row.Package}/{row.Item}", df.sort_values("time")["value"].to_numpy(dtype=float)))
    return out


def extra_candidates():
    out = []
    for name, url in EXTRA.items():
        try:
            df = pd.read_csv(io.BytesIO(fetch(url, os.path.join(CACHE, "extra", name.replace("/", "_") + ".csv"))))
            out.append((name, df.select_dtypes("number").iloc[:, -1].to_numpy(dtype=float)))
        except RuntimeError as ex:
            print(f"  {name}: {ex}")
    return out


def load_manual():
    out = []
    if not os.path.isdir(MANUAL):
        return out
    for f in sorted(os.listdir(MANUAL)):
        if f.endswith(".csv"):
            df = pd.read_csv(os.path.join(MANUAL, f))
            num = df.select_dtypes("number")
            if "value" in df.columns:
                y = (df.sort_values("time") if "time" in df.columns else df)["value"].to_numpy(dtype=float)
            elif num.shape[1] == 1:
                y = num.iloc[:, 0].to_numpy(dtype=float)
            else:
                print(f"  manual/{f}: skipped (need one numeric column or time,value)")
                continue
            out.append((f"manual/{f}", y))
    return out


def preprocess(y):
    w = y[-N_WINDOW:]
    if len(w) < MIN_LEN or not np.all(np.isfinite(w)) or np.ptp(w) == 0:
        return None
    t = np.arange(len(w), dtype=float)
    w = w - np.polyval(np.polyfit(t, w, 1), t)
    w = w - w.mean()
    m = np.max(np.abs(w))
    return None if m == 0 else SUP * w / m


def basis(x, freqs):
    freqs = np.asarray(freqs, float)
    return np.hstack([np.ones((len(x), 1)), np.cos(np.outer(x, freqs)), np.sin(np.outer(x, freqs))])


def r2(y, f):
    return 1 - np.sum((y - f) ** 2) / np.sum((y - y.mean()) ** 2)


def fit(x, y, freqs):
    c, *_ = np.linalg.lstsq(basis(x, freqs), y, rcond=None)
    return c


def moved_fit(xtr, ytr, W, K):
    """Grid 1..W with the K strongest lines freed within +-1 step; variable projection."""
    grid = np.arange(1, W + 1, dtype=float)
    c = fit(xtr, ytr, grid)
    amp = np.hypot(c[1:W + 1], c[W + 1:])
    amp[grid < MIN_MOVE] = -1                      # lines below MIN_MOVE stay fixed
    move = np.sort(np.argsort(amp)[::-1][:K])
    fixed = np.delete(grid, move)

    def loss(w):
        fr = np.r_[fixed, w]
        cc = fit(xtr, ytr, fr)
        return np.mean((ytr - basis(xtr, fr) @ cc) ** 2)
    w0 = grid[move]
    best = None
    for start in (w0, w0 + 0.3, w0 - 0.3):          # a few starts inside the +-1 window
        bnd = [(max(g - 1, FLOOR), g + 1) for g in w0]
        start = np.clip(start, [b[0] for b in bnd], [b[1] for b in bnd])
        res = minimize(loss, start, method="L-BFGS-B", bounds=bnd)
        if best is None or res.fun < best.fun:
            best = res
    fr = np.r_[fixed, best.x]
    return fr, fit(xtr, ytr, fr), best.x, w0


def screen(y):
    n = len(y)
    x = -np.pi + 2 * np.pi * np.arange(n) / n
    ntr = 2 * n // 3
    Wcap = int((MAX_COEF_FRAC * ntr - 1) // 2)
    bands = sorted({min(W, Wcap) for W in BANDS if min(W, Wcap) >= 1})
    out = {f"R2_grid_W{W}": [] for W in bands}
    splits = []
    for s in SPLIT_SEEDS:
        perm = np.random.default_rng(s).permutation(n)
        splits.append((perm[:ntr], perm[ntr:]))
    for tr, te in splits:
        for W in bands:
            g = np.arange(1, W + 1, dtype=float)
            out[f"R2_grid_W{W}"].append(r2(y[te], basis(x[te], g) @ fit(x[tr], y[tr], g)))
    med = {k: float(np.median(v)) for k, v in out.items()}
    W = bands[0]
    if len(bands) > 1 and med[f"R2_grid_W{bands[1]}"] - med[f"R2_grid_W{bands[0]}"] >= BAND_GAIN:
        W = bands[1]
    r_grid = med[f"R2_grid_W{W}"]
    gains = {K: [] for K in KS}; offs = []; wtop = []
    for tr, te in splits:
        g = np.arange(1, W + 1, dtype=float)
        base = r2(y[te], basis(x[te], g) @ fit(x[tr], y[tr], g))
        for K in KS:
            fr, c, wfree, w0 = moved_fit(x[tr], y[tr], W, K)
            gains[K].append(r2(y[te], basis(x[te], fr) @ c) - base)
            if K == 1:
                offs.append(abs(wfree[0] - np.round(wfree[0]))); wtop.append(wfree[0])
    c = fit(x, y, np.arange(1, W + 1, dtype=float))
    xf = np.linspace(-np.pi, np.pi, 4096, endpoint=False)
    sup_fit = float(np.max(np.abs(basis(xf, np.arange(1, W + 1, dtype=float)) @ c)))
    res = dict(n_window=n, band_W=W, **{k: round(v, 4) for k, v in med.items()}, R2_grid=round(r_grid, 4),
               **{f"gain_{K}": round(float(np.median(v)), 4) for K, v in gains.items()},
               top_line=round(float(np.median(wtop)), 3), top_offset=round(float(np.median(offs)), 3),
               sup_fit=round(sup_fit, 3))
    res["top_pinned"] = bool(abs(res["top_line"] - FLOOR) < 0.02)
    res["pass"] = bool(r_grid >= MIN_R2 and res["gain_3"] >= DELTA_GAIN and sup_fit <= 1.0 and not res["top_pinned"])
    return res


def main():
    os.makedirs(CACHE, exist_ok=True)
    print("collecting candidates ...")
    cands = rdatasets_candidates() + extra_candidates() + load_manual()
    rows, seen = [], {}
    for name, y in cands:
        w = preprocess(y)
        if w is None:
            rows.append({"series": name, "status": "skipped (short, NaN or constant)"}); continue
        h = hashlib.sha1(np.round(w, 12).tobytes()).hexdigest()
        if h in seen:
            rows.append({"series": name, "status": f"duplicate of {seen[h]}"}); continue
        seen[h] = name
        rows.append({"series": name, "status": "screened", "n_total": len(y), **screen(w)})
        print(f"  {name}: done")
    res = pd.DataFrame(rows)
    res.to_csv("screening_offgrid.csv", index=False)
    sc = res[res.status == "screened"].copy()
    passed = sc[sc["pass"]].sort_values("gain_3", ascending=False)
    ok_ctrl = (sc.R2_grid >= MIN_R2) & (sc.gain_3 <= CONTROL_GAIN)
    ctrl = sc[ok_ctrl & (sc.series == "datasets/nottem")]
    if not len(ctrl):
        ctrl = sc[ok_ctrl & (sc.top_offset <= 0.1) & ~sc.top_pinned].sort_values("R2_grid", ascending=False)
    cols = ["series", "n_window", "band_W", "R2_grid", "gain_1", "gain_2", "gain_3", "top_line", "top_offset", "sup_fit"]
    print(f"\nscreened {len(sc)} distinct series ({len(res) - len(sc)} skipped or duplicate); {len(passed)} pass")
    if len(passed):
        print(passed[cols].to_string(index=False))
        print(f"\nselected for the circuit runs (pre-specified rule, at most {MAX_SELECT}):")
        print("\n".join("  " + s for s in passed.series.head(MAX_SELECT)))
    if len(ctrl):
        print(f"\nnegative control: {ctrl.series.iloc[0]}")
        print(ctrl[cols].head(1).to_string(index=False))
    print("\nfull table: screening_offgrid.csv")


if __name__ == "__main__":
    sys.exit(main())
