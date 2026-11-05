"""Additional single-line experiments (Section 4.1, Appendix D).

near_zero  targets near zero frequency: single-qubit circuit, Adam on minibatches, cold and warm (part_B).
optimiser  optimiser sweep in the warm-up study's setting (window of four periods, omega = 5.3), starts 0.5 ... 1.9 steps,
           cold and warm, Adam lr in {3e-4, 1e-3, 3e-3, 1e-2} and SGD lr in {0.03, 0.1, 0.3}, minibatch 40, 7000 steps (part_C).
shot_noise shot noise on the final approach: single qubit, exact warm-up (2000 ansatz-only steps), then the prefactor alone is
           trained with parameter-shift gradients whose circuit evaluations are estimated from S shots (part_D).

Usage: python extra_exps.py B|C|D|all      (writes OUT/near_zero.csv, optimiser.csv, shot_noise.csv)
"""
import os, sys, numpy as np, pandas as pd, jax, jax.numpy as jnp, optax

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tfcore import Circuit, grid_x, fourier_target, split, init_thetas, train_arrays, make_trainer  # noqa: E402

C1 = Circuit(1)
U1 = 4.493409457909064
dsinc = lambda z: np.where(np.abs(z) < 1e-12, 0.0, (z * np.cos(z) - np.sin(z)) / np.where(z == 0, 1, z) ** 2)
NPH = 16
OUT = "single_line_extra"


def coeffs1(alpha, th0, th1, X):
    F = np.asarray(C1.f(jnp.asarray(X), jnp.asarray([alpha]), th0, th1))
    B = np.stack([np.ones_like(X), np.cos(alpha * X), np.sin(alpha * X)], 1)
    return np.linalg.lstsq(B, F, rcond=None)[0]                     # c0, Bc, Cs:  f = c0 + Bc cos + Cs sin


# -------------------------------------------------------------------------------------------------------------- B
def part_B(om_steps=(0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0), offs=(0.3, 0.5), W=2000, total=7000):
    D = 1; X = grid_x(D); rows = []
    for w in om_steps:
        for off in offs:
            for side in (-1, 1):
                a0 = w - side * off
                ph = np.random.default_rng(int(100 * w) + int(10 * off)).uniform(0, 2 * np.pi, NPH)
                Y = np.stack([fourier_target(X, [w], [np.cos(p)], [-np.sin(p)]) for p in ph])
                spl = [split(len(X), s) for s in range(NPH)]
                xtr, ytr = train_arrays(X, Y, spl); keys = jax.random.split(jax.random.PRNGKey(7), NPH)
                for arm, warm in (("cold", 0), ("warm", W)):
                    th0, th1 = init_thetas(C1, list(range(NPH)))
                    a = jnp.full((NPH, 1), a0, dtype=jnp.float64)
                    if warm:
                        a, th0, th1, _ = make_trainer(C1, steps=warm, train_alpha=False)(keys, xtr, ytr, a, th0, th1)
                    af, *_ = make_trainer(C1, steps=total - warm, train_alpha=True)(keys, xtr, ytr, a, th0, th1)
                    for s in range(NPH):
                        fin = abs(abs(float(af[s, 0])) - w)
                        rows.append(dict(om_steps=w, off=off, side=side, arm=arm, seed=s, start=a0,
                                         final_alpha=float(af[s, 0]), final=fin, arrived=fin < 0.05))
        print("B omega", w, flush=True)
    os.makedirs(OUT, exist_ok=True); pd.DataFrame(rows).to_csv(os.path.join(OUT, "near_zero.csv"), index=False)


# -------------------------------------------------------------------------------------------------------------- C
def part_C(D=4, om=5.3, offs=(0.5, 0.9, 1.1, 1.3, 1.5, 1.7, 1.9), W=2000, total=7000):
    X = grid_x(D); rows = []
    opts = [("adam", 3e-4), ("adam", 1e-3), ("adam", 3e-3), ("adam", 1e-2), ("sgd", 0.03), ("sgd", 0.1), ("sgd", 0.3)]

    def trainer(steps, train_alpha, kind, lr):
        opt = optax.adam(lr) if kind == "adam" else optax.sgd(lr)
        mask = 1.0 if train_alpha else 0.0
        def loss(p, xb, yb):
            return jnp.mean((C1.f(xb, p["alpha"], p["th0"], p["th1"]) - yb) ** 2)
        def run(key, xtr, ytr, a, t0, t1):
            p = {"alpha": a, "th0": t0, "th1": t1}; s = opt.init(p)
            idx = jax.random.randint(key, (steps, 40), 0, xtr.shape[0])
            def step(c, ib):
                p, s = c
                gr = jax.grad(loss)(p, xtr[ib], ytr[ib]); gr = {**gr, "alpha": gr["alpha"] * mask}
                u, s = opt.update(gr, s, p)
                return (optax.apply_updates(p, u), s), None
            (p, s), _ = jax.lax.scan(step, (p, s), idx)
            return p["alpha"], p["th0"], p["th1"]
        return jax.jit(jax.vmap(run))
    warm_tr = {o: trainer(W, False, *o) for o in opts}
    joint_tr = {(o, arm): trainer(total - (W if arm == "warm" else 0), True, *o) for o in opts for arm in ("cold", "warm")}
    for off in offs:
        for side in (-1, 1):
            a0 = om - side * off / D
            ph = np.random.default_rng(int(1000 * off) + 53).uniform(0, 2 * np.pi, NPH)
            Y = np.stack([fourier_target(X, [om], [np.cos(p)], [-np.sin(p)]) for p in ph])
            spl = [split(len(X), s) for s in range(NPH)]
            xtr, ytr = train_arrays(X, Y, spl); keys = jax.random.split(jax.random.PRNGKey(7), NPH)
            for o in opts:
                for arm in ("cold", "warm"):
                    th0, th1 = init_thetas(C1, list(range(NPH)))
                    a = jnp.full((NPH, 1), a0, dtype=jnp.float64)
                    if arm == "warm":
                        a, th0, th1 = warm_tr[o](keys, xtr, ytr, a, th0, th1)
                    af, _, _ = joint_tr[(o, arm)](keys, xtr, ytr, a, th0, th1)
                    for s in range(NPH):
                        fin = abs(float(af[s, 0]) - om) * D
                        rows.append(dict(opt=o[0], lr=o[1], arm=arm, off=off, side=side, seed=s,
                                         final=fin, arrived=fin < 0.05))
        print("C off", off, flush=True)
    os.makedirs(OUT, exist_ok=True); pd.DataFrame(rows).to_csv(os.path.join(OUT, "optimiser.csv"), index=False)


# -------------------------------------------------------------------------------------------------------------- D
def part_D(D=4, om=5.3, offs=(0.3, 0.7), shots=(100, 1000, 10000, 100000, 0), W=2000, steps=5000, lr=1e-3, reps=4):
    X = grid_x(D); rows = []

    def make(S):
        def est(f, k):
            if S == 0:
                return f
            return 2 * jax.random.binomial(k, S, jnp.clip((1 + f) / 2, 0, 1)) / S - 1
        opt = optax.adam(lr)

        def run(c, x, y, a0, key):
            def step(carry, k):
                al, st = carry
                ang = al * x
                k1, k2, k3 = jax.random.split(k, 3)
                f = est(c[0] + c[1] * jnp.cos(ang) + c[2] * jnp.sin(ang), k1)
                fp = est(c[0] - c[1] * jnp.sin(ang) + c[2] * jnp.cos(ang), k2)          # angle + pi/2
                fm = est(c[0] + c[1] * jnp.sin(ang) - c[2] * jnp.cos(ang), k3)          # angle - pi/2
                grad = jnp.mean(2 * (f - y) * x * (fp - fm) / 2)
                u, st = opt.update(grad, st, al)
                return (optax.apply_updates(al, u), st), al
            (af, _), tr = jax.lax.scan(step, (a0, opt.init(a0)), jax.random.split(key, steps))
            return af, tr[-500:]
        return jax.jit(jax.vmap(run))
    runners = {S: make(S) for S in shots}
    for off in offs:
        for side in (-1, 1):
            a0 = om - side * off / D
            ph = np.random.default_rng(int(1000 * off) + 71).uniform(0, 2 * np.pi, NPH)
            Y = np.stack([fourier_target(X, [om], [np.cos(p)], [-np.sin(p)]) for p in ph])
            spl = [split(len(X), s) for s in range(NPH)]
            xtr, ytr = train_arrays(X, Y, spl); keys = jax.random.split(jax.random.PRNGKey(7), NPH)
            th0, th1 = init_thetas(C1, list(range(NPH)))
            a = jnp.full((NPH, 1), a0, dtype=jnp.float64)
            a, th0, th1, _ = make_trainer(C1, steps=W, train_alpha=False)(keys, xtr, ytr, a, th0, th1)
            cs = np.array([coeffs1(a0, th0[s], th1[s], np.asarray(X)) for s in range(NPH)])   # ansatz fixed after warm-up
            idx = np.repeat(np.arange(NPH), reps)
            for S in shots:
                kk = jax.random.split(jax.random.PRNGKey(S + 17), NPH * reps)
                af, tail = runners[S](jnp.asarray(cs[idx]), xtr[idx], ytr[idx], jnp.full(NPH * reps, a0), kk)
                af, tail = np.asarray(af), np.asarray(tail)
                for j, s in enumerate(idx):
                    rows.append(dict(off=off, side=side, seed=int(s), shots=S, rep=j % reps,
                                     final=abs(af[j] - om) * D, tail_mean=float(np.mean(np.abs(tail[j] - om))) * D,
                                     tail_sd=float(np.std(tail[j])) * D))
            print("D off", off, side, flush=True)
    os.makedirs(OUT, exist_ok=True); pd.DataFrame(rows).to_csv(os.path.join(OUT, "shot_noise.csv"), index=False)


if __name__ == "__main__":
    parts = {"B": part_B, "C": part_C, "D": part_D}
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    for k, f in parts.items():
        if which in ("all", k):
            f()
