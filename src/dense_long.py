"""Dense grids (g <= 1) of the spacing rerun: are the lines that end near (not on) their targets stuck or slow?

Re-runs the cold and warm arms of spacing_v2 for g = 0.5 and 1 (same targets, splits, seeds, warm-up) for three times
the joint budget, with snapshots of the prefactors every 500 joint steps, and records per target line the distance to
the nearest model line at each snapshot, the full-batch training loss and the full-batch prefactor gradient at the end.

Usage:  python dense_long.py        (writes results_spacing_v2/dense_long.csv)
"""
import os, sys, numpy as np, pandas as pd, jax, jax.numpy as jnp

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2exps as P                                                    # noqa: E402
from p2core import LayeredCircuit, make_target, split, train_runs, nearest_lines, make_alpha_grad  # noqa: E402
import spacing_v2 as S                                                # noqa: E402

FACTOR = 3
OUT = "spacing"
SNAP = 500


def main():
    CFG = P.CFG
    X = np.linspace(-np.pi, np.pi, CFG["NPTS"])
    circ = LayeredCircuit(3, 1)
    rows = []
    for g in (0.5, 1.0):
        tg = S.draw_targets(g, S.NT)
        ys, _ = zip(*[make_target(X, f, a, p) for f, a, p in tg])
        Y = np.stack(ys); R = len(tg); seeds = list(range(R)); splits = [split(len(X), 100 + i) for i in seeds]
        a0 = np.tile(P.alpha_for(f"tscaled{g}", 3, 1, True), (R, 1, 1))
        tr = np.stack([s[0] for s in splits]); xtr = jnp.asarray(X[tr]); ytr = jnp.asarray(np.take_along_axis(Y, tr, 1))
        for arm in ("cold", "warm"):
            steps = FACTOR * (CFG["STEPS"] + (CFG["WARM"] if arm == "cold" else 0))
            res = train_runs(circ, X, Y, splits, a0, seeds, warmup=CFG["WARM"] if arm == "warm" else 0,
                             steps=steps, train_alpha=True, snap_every=SNAP, lr=CFG["LR"])
            gend = np.asarray(make_alpha_grad(circ)(jnp.asarray(res["alpha"]), jnp.asarray(res["th"]), xtr, ytr))
            for r in range(R):
                gaps = np.stack([nearest_lines(res["alpha_snaps"][r, j].ravel(), tg[r][0])[0]
                                 for j in range(len(res["snap_steps"]))])          # (n_snap, 3)
                for i in range(3):
                    row = dict(spacing=g, arm=arm, target=r, line=i, freq=tg[r][0][i],
                               loss_end=float(res["loss_snaps"][r, -1]), grad_end=float(np.abs(gend[r]).max()))
                    row.update({f"gap@{int(s)}": float(gaps[j, i]) for j, s in enumerate(res["snap_steps"])})
                    rows.append(row)
            print(f"g={g} {arm} done", flush=True)
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, "dense_long.csv"), index=False)


if __name__ == "__main__":
    main()
