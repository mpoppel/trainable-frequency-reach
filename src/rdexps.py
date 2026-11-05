"""Real-data runs for the series selected by screen_offgrid.py.

Targets and splits are exactly those of the screen: last min(n, 512) observations, affine trend removed, scaled to
max|y| = 0.8, inputs x_k = -pi + 2 pi k / n_w (one resolution step = one frequency unit), random 2/3 train split
for split seeds 0..4. Each split is run with several theta seeds.

Configurations (n = 4 qubits, band 40 = reach of (1,3,9,27)):
  minimal  : paper circuit, one encoding layer (1,3,9,27)                                 E = 4,  2 x 255 theta
  repeated : two encoding layers, the band-sized block repeated (1,3,9,27, 1,3,9,27)    E = 8,  3 x 255 theta
Arms: fixed (prefactors frozen, WARM + STEPS theta steps), cold (WARM + STEPS joint, equal budget), warm (WARM theta-only
steps, then STEPS joint). Results are cached per (series, configuration) in RES.
"""
import os, time, numpy as np, pandas as pd, jax.numpy as jnp
import screen_offgrid as S
from p2core import LayeredCircuit, train_runs, make_eval, r2, nearest_lines

RES = "results_rd"
CFG = dict(STEPS=5000, WARM=2000, THETA_SEEDS=3, LR=1e-3)
CONFIGS = {
    "minimal":  dict(n=4, L=1, alpha=[1.0, 3.0, 9.0, 27.0]),
    "repeated": dict(n=4, L=2, alpha=[1.0, 3.0, 9.0, 27.0, 1.0, 3.0, 9.0, 27.0]),
}

def configure(**kw):
    CFG.update(kw)

def load_series(name):
    """Rdatasets 'package/item' -> preprocessed window y and inputs x, exactly as in the screen."""
    rel = f"{name}.csv"
    df = pd.read_csv(__import__("io").BytesIO(S.fetch(f"{S.RD}/csv/{rel}", os.path.join(S.CACHE, rel))))
    y = S.preprocess(df.sort_values("time")["value"].to_numpy(dtype=float))
    x = -np.pi + 2 * np.pi * np.arange(len(y)) / len(y)
    return x, y

def splits_for(n):
    ntr = 2 * n // 3
    out = []
    for s in S.SPLIT_SEEDS:
        perm = np.random.default_rng(s).permutation(n)
        out.append((np.sort(perm[:ntr]), np.sort(perm[ntr:])))
    return out

def classical(x, y, W=40, K=3):
    """Screen quantities per split: grid least squares and grid with K lines freed (the classical ceiling
    for a fixed and for a trainable grid), plus the freed line positions on all points."""
    rows = []
    g = np.arange(1, W + 1, dtype=float)
    for s, (tr, te) in zip(S.SPLIT_SEEDS, splits_for(len(y))):
        c = S.fit(x[tr], y[tr], g)
        fr, cm, _, _ = S.moved_fit(x[tr], y[tr], W, K)
        rows.append(dict(split=s, R2_grid=S.r2(y[te], S.basis(x[te], g) @ c),
                         R2_moved=S.r2(y[te], S.basis(x[te], fr) @ cm)))
    _, _, wfree, w0 = S.moved_fit(x, y, W, K)
    return pd.DataFrame(rows), np.asarray(wfree), np.asarray(w0)

def run_series(name, config, arms=("fixed", "cold", "warm"), W=40):
    os.makedirs(RES, exist_ok=True)
    path = os.path.join(RES, f"{name.replace('/', '__')}__{config}.csv")
    if os.path.exists(path):
        return pd.read_csv(path)
    t0 = time.time()
    x, y = load_series(name)
    spl = splits_for(len(y))
    cf = CONFIGS[config]; n, L = cf["n"], cf["L"]
    circ = LayeredCircuit(n, L); ev = make_eval(circ)
    _, wfree, _ = classical(x, y, W)
    runs = [(si, ts) for si in range(len(spl)) for ts in range(CFG["THETA_SEEDS"])]
    R = len(runs)
    Y = np.tile(y, (R, 1)); splits = [spl[si] for si, _ in runs]
    seeds = [100 * si + ts for si, ts in runs]
    rows, fits = [], {}
    for arm in arms:
        a0 = np.tile(np.asarray(cf["alpha"], float).reshape(L, n), (R, 1, 1))
        if arm != "fixed" and L > 1:      # tiny jitter between repeated copies, as in Part 2
            a0[:, 1:, :] *= 1.002
        res = train_runs(circ, x, Y, splits, a0, seeds, warmup=CFG["WARM"] if arm == "warm" else 0,
                         steps=CFG["STEPS"] + (CFG["WARM"] if arm in ("fixed", "cold") else 0),   # equal total budget
                         train_alpha=arm != "fixed", lr=CFG["LR"])
        F = np.asarray(ev(jnp.asarray(x), jnp.asarray(res["alpha"]), jnp.asarray(res["th"])))
        fits[arm] = F[0]                                   # first run (split 0, theta seed 0) for plotting
        for r, (si, ts) in enumerate(runs):
            tr, te = splits[r]
            g_start, _, _ = nearest_lines(res["alpha_start"][r].ravel(), wfree)
            g_end, _, _ = nearest_lines(res["alpha"][r].ravel(), wfree)
            rows.append(dict(series=name, config=config, arm=arm, split=S.SPLIT_SEEDS[si], theta_seed=ts,
                             E=n * L, theta_params=(L + 1) * circ.np_,
                             r2=r2(y[te], F[r, te]), r2_train=r2(y[tr], F[r, tr]),
                             alpha_move=float(np.max(np.abs(res["alpha"][r] - res["alpha_start"][r]))),
                             **{f"gap_start_{i}": float(v) for i, v in enumerate(g_start)},
                             **{f"gap_end_{i}": float(v) for i, v in enumerate(g_end)},
                             **{f"line_{i}": float(v) for i, v in enumerate(wfree)}))
    np.savez(path.replace(".csv", "_fit0.npz"), x=x, y=y, train=splits[0][0], **fits)
    df = pd.DataFrame(rows); df.to_csv(path, index=False)
    print(f"  [{name} / {config}] {R} runs x {len(arms)} arms in {time.time() - t0:.0f}s")
    return df
