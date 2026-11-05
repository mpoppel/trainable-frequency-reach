"""Classical baselines on the P2-8 targets (same targets, inputs, train/test splits and run indices).

  rff   : random Fourier features phi(x) = sqrt(2/D) cos(W x + b), W ~ N(0, sigma^2), b ~ U[0, 2 pi), ridge 1e-3.
          Sweep D (at sigma = 8) and sigma (at D = 129 = trainable parameters of the k = 3 quantum model).
  mlp   : coordinate MLP, two hidden layers of 128 tanh units (scikit-learn, Adam, up to 5000 iterations).
  ctf   : classical trainable frequencies, f(x) = c0 + sum_j a_j cos(nu_j x) + b_j sin(nu_j x), K = 13 lines,
          frequencies and amplitudes trained with Adam (lr 1e-3, minibatch 40, 5000 joint steps; warm arm first
          2000 amplitude-only steps), as for the circuits. Inits: 'grid' nu = 1..13 (spacing one step), 'random'
          nu ~ U[0.5, 13.5], and 'fixed' = grid with frequencies frozen (7000 amplitude steps). This is the same
          resolution problem without prefactor coupling: every line moves on its own.
Results are cached per (family, method) in RES/classical/.
"""
import os, time, numpy as np, pandas as pd
import jax, jax.numpy as jnp, optax
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
import p2exps as P
from p2core import make_target, split, r2

RES = "results_baselines"
jax.config.update("jax_enable_x64", True)

def data(fam, NS=5):
    tg = P.p28_targets(fam, 3, NS)
    X = np.linspace(-np.pi, np.pi, P.CFG["NPTS"])
    Y = np.stack([make_target(X, f, a, p)[0] for f, a, p in tg])
    splits = [split(len(X), 100 + r) for r in range(len(tg))]
    return X, Y, splits, tg

def _path(fam, name):
    d = os.path.join(RES, "classical"); os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{fam}_{name}.csv")

def run_rff(fam, NS=5, Ds=(8, 16, 32, 64, 129, 256, 512), sigmas=(2, 5, 8, 15), D_sigma=129, sigma_D=8):
    path = _path(fam, "rff")
    if os.path.exists(path):
        return pd.read_csv(path)
    X, Y, splits, _ = data(fam, NS); rows = []
    grid = [(D, sigma_D) for D in Ds] + [(D_sigma, s) for s in sigmas if s != sigma_D]
    for r in range(len(Y)):
        tr, te = splits[r]
        for D, sg in grid:
            rng = np.random.default_rng(100000 * r + 10 * D + sg)
            W = rng.normal(0, sg, D); b = rng.uniform(0, 2 * np.pi, D)
            phi = lambda x: np.sqrt(2 / D) * np.cos(np.outer(x, W) + b)
            m = Ridge(alpha=1e-3).fit(phi(X[tr]), Y[r, tr])
            rows.append(dict(family=fam, method="rff", target=r, D=D, sigma=sg,
                             r2=r2(Y[r, te], m.predict(phi(X[te]))), r2_train=r2(Y[r, tr], m.predict(phi(X[tr])))))
    df = pd.DataFrame(rows); df.to_csv(path, index=False); return df

def run_mlp(fam, NS=5, max_iter=5000):
    path = _path(fam, "mlp")
    if os.path.exists(path):
        return pd.read_csv(path)
    X, Y, splits, _ = data(fam, NS); rows = []
    for r in range(len(Y)):
        tr, te = splits[r]
        m = MLPRegressor(hidden_layer_sizes=(128, 128), activation="tanh", max_iter=max_iter, random_state=r,
                         learning_rate_init=1e-3, tol=1e-7, n_iter_no_change=200)
        m.fit(X[tr, None], Y[r, tr])
        rows.append(dict(family=fam, method="mlp", target=r, r2=r2(Y[r, te], m.predict(X[te, None])),
                         r2_train=r2(Y[r, tr], m.predict(X[tr, None]))))
    df = pd.DataFrame(rows); df.to_csv(path, index=False); return df

# ---------------------------------------------------------------- classical trainable frequencies
def _ctf_f(p, x):
    ph = jnp.outer(x, p["nu"])
    return p["c0"] + jnp.cos(ph) @ p["a"] + jnp.sin(ph) @ p["b"]

def _ctf_trainer(steps, lr, batch, train_nu):
    opt = optax.adam(lr); mask = 1.0 if train_nu else 0.0
    def loss(p, xb, yb):
        return jnp.mean((_ctf_f(p, xb) - yb) ** 2)
    def train(key, xtr, ytr, p):
        s = opt.init(p)
        idx = jax.random.randint(key, (steps, batch), 0, xtr.shape[0])
        def step(c, ib):
            p, s = c
            g = jax.grad(loss)(p, xtr[ib], ytr[ib])
            g = {**g, "nu": g["nu"] * mask}
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), None
        (p, s), _ = jax.lax.scan(step, (p, s), idx)
        return p
    return jax.jit(jax.vmap(train))

def run_ctf(fam, NS=5, K=13, steps=None, warm=None, lr=1e-3, batch=40):
    path = _path(fam, "ctf")
    if os.path.exists(path):
        return pd.read_csv(path)
    steps = steps or P.CFG["STEPS"]; warm = P.CFG["WARM"] if warm is None else warm
    X, Y, splits, tg = data(fam, NS); R = len(Y)
    tr = np.stack([s[0] for s in splits]); xtr = jnp.asarray(X[tr]); ytr = jnp.asarray(np.take_along_axis(Y, tr, 1))
    rng = np.random.default_rng(P._seed(f"ctf init {fam}"))
    inits = {"grid": np.tile(np.arange(1, K + 1, dtype=float), (R, 1)),
             "random": np.sort(rng.uniform(0.5, K + 0.5, (R, K)), 1)}
    rows = []
    for init, nu0 in inits.items():
        arms = ("fixed", "cold", "warm") if init == "grid" else ("cold", "warm")
        arms = tuple(a for a in arms if a in P.CFG.get("ONLY_ARMS", arms))
        for arm in arms:
            ra = np.random.default_rng(1000 + K)                     # same amplitude init for every arm and init
            p = {"nu": jnp.asarray(nu0), "a": jnp.asarray(ra.normal(0, 0.1, (R, K))),
                 "b": jnp.asarray(ra.normal(0, 0.1, (R, K))), "c0": jnp.zeros(R)}
            keys = jax.random.split(jax.random.PRNGKey(7), R)
            if arm == "warm":
                p = _ctf_trainer(warm, lr, batch, False)(keys, xtr, ytr, p)
            n_steps = steps + (warm if arm in ("fixed", "cold") else 0)            # equal total budget for all arms
            p = _ctf_trainer(n_steps, lr, batch, arm != "fixed")(jax.random.split(jax.random.PRNGKey(8), R), xtr, ytr, p)
            F = np.asarray(jax.vmap(_ctf_f, in_axes=(0, None))(p, jnp.asarray(X)))
            for r in range(R):
                trr, te = splits[r]
                nu = np.asarray(p["nu"][r])
                gap0 = [np.min(np.abs(nu0[r] - w)) for w in tg[r][0]]
                gap1 = [np.min(np.abs(nu - w)) for w in tg[r][0]]
                rows.append(dict(family=fam, method="ctf", init=init, arm=arm, target=r,
                                 r2=r2(Y[r, te], F[r, te]), r2_train=r2(Y[r, trr], F[r, trr]),
                                 gap_start_max=float(np.max(gap0)), gap_final_max=float(np.max(gap1)),
                                 far_start=bool(np.max(gap0) > 1)))
    df = pd.DataFrame(rows); df.to_csv(path, index=False); return df
