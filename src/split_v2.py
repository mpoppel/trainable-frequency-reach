"""Velocity split for the redesigned grid-spacing experiment (spacing_v2.py), replacing p2_7b_forces / p27b_split.

Re-creates the start of joint training of spacing_v2 (same targets, splits, theta seeds, warm-up) and splits the
prefactor gradient into per-line pulls. With alpha = (g, 3g, 9g) every digit pattern t gives a distinct line m g
(balanced ternary, m = -13..13), so the model is f(x) = sum_m c_m e^{i m g x}, periodic in 2 pi / g; one period
sampled at M points gives the c_m exactly (DFT). Moving the line pair +-m alone changes the loss at rate
    F_m = mean_x 2 (f - y) * 2 Re(i x c_m e^{i m g x})        (training points, as the gradient g0),
and g0_j = sum_{m>0} t_j(m) F_m (checked: column recon_err). The nearest line of target i (pattern t_i) moves at
    v_i = -(t_i . g0) = own_i + cross_i,  own_i = -|t_i|^2 F_{m_i},  cross_i = -sum_{m != m_i} (t_i . t_m) F_m,
cross_i split into the other two target lines and the spectator lines; each term split into a self part (f) and a
target-driven part (-y). The same split is evaluated after 100 joint steps (state only; amplitudes and own pull).

Usage:  python split_v2.py      (writes results_spacing_v2/split/g{g}.csv)
"""
import os, sys, time, itertools
import numpy as np, pandas as pd, jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2exps as P                                                   # noqa: E402
from p2core import LayeredCircuit, make_target, split, train_runs, make_eval   # noqa: E402
import spacing_v2 as S                                               # noqa: E402

M = 64
EARLY = 100
OUT = os.path.join("spacing", "split")


def coeffs(ev, al, th, g):
    xp = 2 * np.pi * np.arange(M) / (g * M)
    Fp = np.asarray(ev(jnp.asarray(xp), al, th))
    return Fp, xp


def main():
    os.makedirs(OUT, exist_ok=True)
    CFG = P.CFG
    X = np.linspace(-np.pi, np.pi, CFG["NPTS"])
    circ = LayeredCircuit(3, 1); ev = make_eval(circ)
    Tpat = np.array(list(itertools.product([-1, 0, 1], repeat=3)), float)
    mval = (Tpat @ np.array([1.0, 3.0, 9.0])).astype(int)
    pos = {m: Tpat[i] for i, m in enumerate(mval) if m > 0}
    ms = np.array(sorted(pos)); Tp = np.stack([pos[m] for m in ms])           # (13, 3)
    for g in S.GS:
        path = os.path.join(OUT, f"g{g}.csv")
        if os.path.exists(path):
            continue
        t0 = time.time(); rows = []
        tg = S.draw_targets(g, S.NT)
        ys, _ = zip(*[make_target(X, f, a, p) for f, a, p in tg])
        Y = np.stack(ys); R = len(tg); seeds = list(range(R)); splits = [split(len(X), 100 + i) for i in seeds]
        a0 = np.tile(P.alpha_for(f"tscaled{g}", 3, 1, True), (R, 1, 1))
        for arm in ("cold", "warm"):
            res = train_runs(circ, X, Y, splits, a0, seeds, warmup=CFG["WARM"] if arm == "warm" else 0,
                             steps=EARLY, train_alpha=True, lr=CFG["LR"])
            states = {"start": (jnp.asarray(res["alpha_start"]), jnp.asarray(res["th_start"])),
                      "early": (jnp.asarray(res["alpha"]), jnp.asarray(res["th"]))}
            for when, (al, th) in states.items():
                for r in range(R):
                    gr = float(al[r].ravel()[0])                        # current spacing (prefactor 1)
                    alr = np.asarray(al[r]).ravel()
                    lines = Tp @ alr                                     # current line positions
                    xp = 2 * np.pi * np.arange(M) / (g * M)
                    if when == "start":
                        Fp = np.asarray(ev(jnp.asarray(xp), al[r:r + 1], th[r:r + 1]))[0]
                        c = np.array([np.mean(Fp * np.exp(-1j * m * g * xp)) for m in ms])
                    else:                                                # off-grid: least squares on many points
                        xx = np.linspace(-np.pi, np.pi, 2048)
                        ff = np.asarray(ev(jnp.asarray(xx), al[r:r + 1], th[r:r + 1]))[0]
                        Bm = np.concatenate([np.ones((len(xx), 1)), np.exp(1j * np.outer(xx, lines)),
                                             np.exp(-1j * np.outer(xx, lines))], 1)
                        sol = np.linalg.lstsq(Bm, ff.astype(complex), rcond=None)[0]
                        c = sol[1:14]
                    tr = splits[r][0]; x = X[tr]; y = Y[r, tr]
                    f = np.asarray(ev(jnp.asarray(x), al[r:r + 1], th[r:r + 1]))[0]
                    dm = 2 * np.real(1j * x[None, :] * c[:, None] * np.exp(1j * np.outer(lines, x)))
                    F = np.mean(2 * (f - y)[None, :] * dm, 1)
                    Fs = np.mean(2 * f[None, :] * dm, 1); Ft = np.mean(-2 * y[None, :] * dm, 1)
                    recon = Tp.T @ F
                    freqs = tg[r][0]
                    li = [int(np.argmin(np.abs(ms * g - w))) for w in freqs]        # assigned (start) lines
                    for i, w in enumerate(freqs):
                        ti = Tp[li[i]]; delta = w - lines[li[i]]
                        coup = Tp @ ti
                        contrib = -coup * F
                        own = contrib[li[i]]
                        others = [li[j] for j in range(len(freqs)) if j != i]
                        cross_tgt = contrib[others].sum()
                        cs, ct = -coup * Fs, -coup * Ft
                        row = dict(spacing=g, arm=arm, when=when, target=r, line=i, freq=w,
                                   gap=abs(delta), delta=delta, m=int(ms[li[i]]), weight=float(ti @ ti),
                                   v=float(ti @ (-recon)), own=own, cross_targets=cross_tgt,
                                   cross_spectators=contrib.sum() - own - cross_tgt,
                                   amp_line=float(np.abs(c[li[i]])),
                                   own_self=cs[li[i]], own_tgt=ct[li[i]], v_self=cs.sum(), v_tgt=ct.sum())
                        if when == "start":
                            g0 = res["g0"][r].ravel()
                            row["recon_err"] = float(np.max(np.abs(recon - g0)) / max(np.max(np.abs(g0)), 1e-30))
                            row["v_g0"] = float(-(ti @ g0))
                        rows.append(row)
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  [split_v2/g{g}] {R} targets x 2 arms in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
