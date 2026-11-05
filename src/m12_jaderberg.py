"""M12: the motivating example in the setting of Jaderberg et al. (2024), Fig. 3.

Their setting (Sec. IV and App. B): data y(x) = (1/|Omega|) sum_{w in Omega} cos(w x), n_d = ceil(2 |D| max Omega) points
equally spaced in D = [-4 pi, 4 pi]; seven data sets with 1..7 frequencies equally spaced in [1, 3]; N = 4 qubits,
feature map exp(-i x sum_m theta_m Y_m / 2) (simple generator), L = 8 layers of the hardware-efficient ansatz of their
Fig. 6a (RX RY RX on every qubit, CNOT ring 0->1->2->3->0), cost operator sum_m Z_m, Adam lr 1e-3, batch 2, 4000
iterations. Trainable-frequency (TF) models start at theta = 1. Assumed where the paper is silent: the feature map
acts on |0000> before the ansatz; ansatz angles U[0, 2 pi]; training on all n_d points (their Fig. 3 reports MSE).

On [-4 pi, 4 pi] one resolution step is pi/T = 0.25 frequency units, so the integer lines of theta = 1 are four steps
apart and the targets lie 0, 0.8, 1.33, 1.6 or 2 steps from the nearest start line.

Arms:  FF unit   theta = 1 fixed (their 'simple')     TF unit  theta = 1 trained (their 'trainable')
       FF grid   theta = 0.25 (1,3,9,27) fixed          TF grid  same, trained;  TF grid warm  1000 ansatz-only + 3000 joint
Output: m12_runs.csv (MSE on the data points and on a dense grid), m12_lines.csv (per target line: start and final
distance to the nearest model line, in steps).

Usage: python m12_jaderberg.py [--quick]
"""
import os, sys, itertools, numpy as np, pandas as pd, jax, jax.numpy as jnp, optax
jax.config.update("jax_enable_x64", True)

N, L = 4, 8
OUT = "jaderberg"
T = 4 * np.pi
STEP = np.pi / T
SEEDS = 10
ITERS, BATCH, LR, WARM = 4000, 2, 1e-3, 1000

I2 = jnp.eye(2, dtype=jnp.complex128)


def rx(a):
    c, s = jnp.cos(a / 2), jnp.sin(a / 2)
    return jnp.array([[c, -1j * s], [-1j * s, c]])


def ry(a):
    c, s = jnp.cos(a / 2), jnp.sin(a / 2)
    return jnp.array([[c, -s], [s, c]]).astype(jnp.complex128)


def apply1(psi, U, q):
    psi = jnp.moveaxis(psi, q, 0)
    psi = jnp.tensordot(U, psi, axes=1)
    return jnp.moveaxis(psi, 0, q)


def cnot(psi, c, t):
    psi = jnp.moveaxis(psi, (c, t), (0, 1))
    psi = psi.at[1].set(psi[1, ::-1])
    return jnp.moveaxis(psi, (0, 1), (c, t))


ZSUM = None


def model(x, theta_f, theta_a):
    """x scalar; theta_f (N,); theta_a (L, N, 3). Returns <sum Z>."""
    psi = jnp.zeros((2,) * N, dtype=jnp.complex128).at[(0,) * N].set(1.0)
    for q in range(N):
        psi = apply1(psi, ry(theta_f[q] * x), q)
    for l in range(L):
        for q in range(N):
            psi = apply1(psi, rx(theta_a[l, q, 0]), q)
            psi = apply1(psi, ry(theta_a[l, q, 1]), q)
            psi = apply1(psi, rx(theta_a[l, q, 2]), q)
        for q in range(N):
            psi = cnot(psi, q, (q + 1) % N)
    p = jnp.abs(psi) ** 2
    z = 0.0
    for q in range(N):
        z = z + jnp.sum(jnp.moveaxis(p, q, 0)[0]) - jnp.sum(jnp.moveaxis(p, q, 0)[1])
    return z


fmodel = jax.vmap(model, in_axes=(0, None, None))


def make_train(iters, train_f, warm=0):
    opt = optax.adam(LR)

    def loss(p, xb, yb):
        return jnp.mean((fmodel(xb, p["f"], p["a"]) - yb) ** 2)

    def run(key, x, y, f0, a0):
        p = {"f": f0, "a": a0}; s = opt.init(p)
        idx = jax.random.randint(key, (iters, BATCH), 0, x.shape[0])
        mask = jnp.where(jnp.arange(iters) < warm, 0.0, 1.0) * (1.0 if train_f else 0.0)

        def step(carry, inp):
            p, s = carry
            ib, m = inp
            g = jax.grad(loss)(p, x[ib], y[ib])
            g = {"f": g["f"] * m, "a": g["a"]}
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), None
        (p, s), _ = jax.lax.scan(step, (p, s), (idx, mask))
        return p["f"], p["a"]
    return jax.jit(jax.vmap(run, in_axes=(0, None, None, None, 0)))


PATTERNS = np.array(list(itertools.product([-1, 0, 1], repeat=N)), float)


def lines(theta_f):
    nu = PATTERNS @ np.asarray(theta_f)
    return np.unique(np.round(nu[nu > 1e-9], 12))


def main(quick=False):
    global ITERS, SEEDS
    if quick:
        ITERS, SEEDS = 200, 2
    arms = {"FF unit": (np.ones(N), False, 0), "TF unit": (np.ones(N), True, 0),
            "FF grid": (0.25 * 3.0 ** np.arange(N), False, 0), "TF grid": (0.25 * 3.0 ** np.arange(N), True, 0),
            "TF grid warm": (0.25 * 3.0 ** np.arange(N), True, WARM)}
    runs, lrows = [], []
    for k in range(1, 8):
        om = np.linspace(1, 3, k)
        nd = int(np.ceil(2 * (2 * T) * om.max()))
        x = np.linspace(-T, T, nd); y = np.mean(np.cos(np.outer(x, om)), 1)
        xd = np.linspace(-T, T, 4000); yd = np.mean(np.cos(np.outer(xd, om)), 1)
        rng = np.random.default_rng(100 + k)
        a0 = jnp.asarray(rng.uniform(0, 2 * np.pi, (SEEDS, L, N, 3)))
        keys = jax.random.split(jax.random.PRNGKey(k), SEEDS)
        for arm, (f0, tf, warm) in arms.items():
            ff, aa = make_train(ITERS, tf, warm)(keys, jnp.asarray(x), jnp.asarray(y), jnp.asarray(f0), a0)
            for s in range(SEEDS):
                pred = np.asarray(fmodel(jnp.asarray(x), ff[s], aa[s]))
                pd_ = np.asarray(fmodel(jnp.asarray(xd), ff[s], aa[s]))
                runs.append(dict(k=k, arm=arm, seed=s, n_points=nd, mse=np.mean((pred - y) ** 2),
                                 mse_dense=np.mean((pd_ - yd) ** 2), theta=np.round(np.asarray(ff[s]), 4).tolist()))
                l0, l1 = lines(f0), lines(ff[s])
                for i, w in enumerate(om):
                    lrows.append(dict(k=k, arm=arm, seed=s, line=i, freq=w,
                                      start=np.min(np.abs(l0 - w)) / STEP, final=np.min(np.abs(l1 - w)) / STEP))
            print(f"k={k} {arm}: median MSE {np.median([r['mse'] for r in runs[-SEEDS:]]):.4f}", flush=True)
    sfx = "_quick" if quick else ""
    os.makedirs(OUT, exist_ok=True)
    pd.DataFrame(runs).to_csv(os.path.join(OUT, f"m12_runs{sfx}.csv"), index=False)
    pd.DataFrame(lrows).to_csv(os.path.join(OUT, f"m12_lines{sfx}.csv"), index=False)


if __name__ == "__main__":
    main("--quick" in sys.argv)
