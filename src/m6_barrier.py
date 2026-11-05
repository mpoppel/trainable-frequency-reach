"""M6: why did three single-line runs cross the fixed-amplitude barrier?

Step 1  reproduces the warm-up-study runs (exps.e6_warmup_single) that start 1.5 or 1.7 steps from the target
        (768 runs) and checks that the same 11 arrive (final distance < 0.05 step).
Step 2  evaluates the barrier condition of Proposition 3(b) at the start of joint training (as cross_check.py):
        |cos(phi - psi)| min(|sinc'(4.3)|, sinc'(4.7)) > delta_fix.
Step 3  restarts every arrived run from its joint-start state under variants that remove one assumption at a time:
        V0 adam_mb      Adam 1e-3, minibatch 40, joint (original protocol; must reproduce the crossing)
        V1 adam_full    Adam 1e-3, full batch, joint            (removes minibatch noise)
        V2 gd_full      plain gradient descent, full batch, joint, small step (approximates gradient flow)
        V3 gd_frozen    plain gradient descent, full batch, ansatz frozen (fixed coefficients: the proposition's setting)
        V4 adam_frozen  Adam 1e-3, minibatch 40, ansatz frozen  (optimiser noise with fixed coefficients)
        and logs, along V0, the line's coefficients and the barrier condition, to see whether the condition still
        holds when the line passes the first side lobe.

Usage:  python m6_barrier.py      (writes m6_runs.csv, m6_variants.csv, m6_traj.csv)
"""
import os, sys, numpy as np, pandas as pd, jax, jax.numpy as jnp, optax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfcore import Circuit, grid_x, fourier_target, split, init_thetas, train_arrays, make_trainer  # noqa: E402

C = Circuit(1)
OUT = "barrier"
SEEDS = 16
TOTAL = 7000
U1 = 4.493409457909064
gfar = lambda z: (z + 1) / z ** 2
dsinc = lambda z: (z * np.cos(z) - np.sin(z)) / z ** 2
PULL = min(-dsinc(4.3), dsinc(4.7))


def setup(D, om, so, side):
    X = grid_x(D); a0 = om - side * so / D
    rng = np.random.default_rng(int(1000 * so) + int(10 * om) + D); ph = rng.uniform(0, 2 * np.pi, SEEDS)
    Y = np.stack([fourier_target(X, [om], [np.cos(p)], [-np.sin(p)]) for p in ph])
    spl = [split(len(X), s) for s in range(SEEDS)]
    return X, Y, ph, spl, a0


def joint_start(X, Y, spl, a0, W):
    th0, th1 = init_thetas(C, list(range(SEEDS)))
    a = jnp.full((SEEDS, 1), a0, dtype=jnp.float64)
    keys = jax.random.split(jax.random.PRNGKey(7), SEEDS)
    xtr, ytr = train_arrays(X, Y, spl)
    if W > 0:
        a, th0, th1, _ = make_trainer(C, steps=W, train_alpha=False)(keys, xtr, ytr, a, th0, th1)
    return a, th0, th1, keys, xtr, ytr


def coeffs(alpha, th0, th1, X):
    """f = c0 + B cos(alpha x) + C sin(alpha x) exactly for one qubit; returns (c0, amplitude, phase)."""
    F = np.asarray(C.f(jnp.asarray(X), jnp.asarray(alpha), th0, th1))
    a = float(alpha[0]); B = np.stack([np.ones_like(X), np.cos(a * X), np.sin(a * X)], 1)
    c = np.linalg.lstsq(B, F, rcond=None)[0]
    return c[0], np.hypot(c[1], c[2]), np.arctan2(-c[2], c[1])


def condition(om, D, X, y, alpha, th0, th1):
    B = np.stack([np.ones_like(X), np.cos(om * X), np.sin(om * X)], 1); tc = np.linalg.lstsq(B, y, rcond=None)[0]
    H = np.hypot(tc[1], tc[2]); psi = np.arctan2(-tc[2], tc[1])
    c0, A, phi = coeffs(alpha, th0, th1, X)
    An, dn = A / H, (c0 - tc[0]) / H; Om = om * D * np.pi
    delta = gfar(2 * Om - 5) + An * gfar(2 * Om - 10) + 2 * abs(dn) * gfar(Om - 5)
    cm = np.cos(phi - psi)
    return dict(A=An, d=dn, cos=cm, delta=delta, pull=abs(cm) * PULL, holds=abs(cm) * PULL > delta)


def make_runner(steps, train_alpha, train_theta, opt_name, batch, lr, every):
    opt = optax.adam(lr) if opt_name == "adam" else optax.sgd(lr)
    am, tm = (1.0 if train_alpha else 0.0), (1.0 if train_theta else 0.0)

    def loss_fn(p, xb, yb):
        return jnp.mean((C.f(xb, p["alpha"], p["th0"], p["th1"]) - yb) ** 2)

    def run(key, xtr, ytr, a, t0, t1):
        p = {"alpha": a, "th0": t0, "th1": t1}; s = opt.init(p)
        idx = jax.random.randint(key, (steps, batch or 1), 0, xtr.shape[0])

        def step(carry, ib):
            p, s = carry
            xb, yb = (xtr[ib], ytr[ib]) if batch else (xtr, ytr)
            g = jax.grad(loss_fn)(p, xb, yb)
            g = {"alpha": g["alpha"] * am, "th0": g["th0"] * tm, "th1": g["th1"] * tm}
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), (p["alpha"], p["th0"], p["th1"])
        (p, s), tr = jax.lax.scan(step, (p, s), idx)
        return p["alpha"], tuple(t[::every] for t in tr)
    return jax.jit(run)


VARIANTS = {  # name: (steps, train_theta, optimiser, batch, lr)
    "V0 adam_mb": (TOTAL, True, "adam", 40, 1e-3),
    "V1 adam_full": (TOTAL, True, "adam", None, 1e-3),
    "V2 gd_full": (200000, True, "sgd", None, 0.02),
    "V3 gd_frozen": (200000, False, "sgd", None, 0.02),
    "V4 adam_frozen": (TOTAL, False, "adam", 40, 1e-3),
}


def main():
    os.makedirs(OUT, exist_ok=True)
    # step 1: reproduce the 768 runs, keep those that arrive
    rows = []
    for D in (1, 4):
        for om in (5.0, 5.3):
            for so in (1.5, 1.7):
                for side in (-1, 1):
                    X, Y, ph, spl, a0 = setup(D, om, so, side)
                    for W in (0, 500, 2000):
                        a, t0, t1, keys, xtr, ytr = joint_start(X, Y, spl, a0, W)
                        af, *_ = make_trainer(C, steps=TOTAL - W, train_alpha=True)(keys, xtr, ytr, a, t0, t1)
                        for s in range(SEEDS):
                            gap = abs(float(af[s, 0]) - om) * D
                            rows.append(dict(D=D, omega=om, steps_off=so, side=side, W=W, seed=s, final_gap=gap,
                                             arrived=gap < 0.05))
            print("step 1", D, om, flush=True)
    R = pd.DataFrame(rows); R.to_csv(os.path.join(OUT, "m6_runs.csv"), index=False)
    arr = R[R.arrived]
    print(f"arrived: {len(arr)} of {len(R)}")

    # steps 2 and 3
    out, traj = [], []
    for (D, om, so, side, W), grp in arr.groupby(["D", "omega", "steps_off", "side", "W"]):
        X, Y, ph, spl, a0 = setup(D, om, so, side)
        a, t0, t1, keys, xtr, ytr = joint_start(X, Y, spl, a0, W)
        for s in grp.seed:
            cond0 = condition(om, D, X, Y[s], np.asarray(a[s]), t0[s], t1[s])
            base = dict(D=D, omega=om, steps_off=so, side=side, W=W, seed=int(s), **{k + "_0": v for k, v in cond0.items()})
            for name, (steps, tth, on, bs, lr) in VARIANTS.items():
                every = max(1, steps // 700)
                af, (A, T0, T1) = make_runner(steps, True, tth, on, bs, lr, every)(
                    keys[s], xtr[s], ytr[s], a[s], t0[s], t1[s])
                A = np.asarray(A)[:, 0]
                gap = np.abs(A - om) * D
                cross = np.where(gap < U1 / np.pi - 0.0)[0]          # first time inside the first side lobe
                fin = abs(float(af[0]) - om) * D
                out.append(dict(base, variant=name, final_gap=fin, arrived=fin < 0.05, min_gap=gap.min(),
                                crossed_lobe=len(cross) > 0, cross_step=int(cross[0] * every) if len(cross) else -1))
                if name == "V0 adam_mb":                              # condition along the original trajectory
                    for k in range(0, len(A), 7):
                        c = condition(om, D, X, Y[s], A[k:k + 1], T0[k], T1[k])
                        traj.append(dict(D=D, omega=om, steps_off=so, side=side, W=W, seed=int(s), step=k * every,
                                         gap=gap[k], **c))
            print("run", D, om, so, side, W, int(s), flush=True)
    V = pd.DataFrame(out); V.to_csv(os.path.join(OUT, "m6_variants.csv"), index=False)
    pd.DataFrame(traj).to_csv(os.path.join(OUT, "m6_traj.csv"), index=False)
    pd.set_option("display.width", 220)
    print(V.pivot_table(index=["D", "omega", "steps_off", "side", "W", "seed", "holds_0"], columns="variant",
                        values="arrived").to_string())


def population_check(D=4, om=5.3, so=1.5, side=-1, W=500, s=1, steps=100000, lr=0.04):
    """Marginal run: frozen coefficients, gradient descent on (a) the training split, (b) all grid points, (c) 4000
    equally spaced points (population loss). Returns final and minimal distance (steps) and the barrier condition."""
    X, Y, ph, spl, a0 = setup(D, om, so, side)
    a, t0, t1, keys, xtr, ytr = joint_start(X, Y, spl, a0, W)
    Xd = np.linspace(-D * np.pi, D * np.pi, 4000); yd = np.cos(om * Xd + ph[s])
    rows = []
    for lab, x, y in (("train split", np.asarray(xtr[s]), np.asarray(ytr[s])), ("all grid points", X, Y[s]),
                      ("dense (population)", Xd, yd)):
        af, (A, _, _) = make_runner(steps, True, False, "sgd", None, lr, 1000)(keys[s], jnp.asarray(x), jnp.asarray(y),
                                                                              a[s], t0[s], t1[s])
        c = condition(om, D, x, y, np.asarray(a[s]), t0[s], t1[s])
        rows.append(dict(points=lab, n=len(x), final=abs(float(af[0]) - om) * D,
                         min_gap=float(np.min(np.abs(np.asarray(A)[:, 0] - om)) * D), pull=c["pull"], delta=c["delta"]))
    df = pd.DataFrame(rows); os.makedirs(OUT, exist_ok=True); df.to_csv(os.path.join(OUT, "m6_population.csv"), index=False)
    return df


if __name__ == "__main__":
    main()
    population_check()
