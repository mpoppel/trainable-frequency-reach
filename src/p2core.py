"""Part 2 core: layered trainable-frequency circuits, training with snapshots, and line metrics.

Circuit (n qubits, L encoding layers):
    |0> -> SU(2^n)(th_0) -> [RX(alpha_{l,q} x) on every wire q] -> SU(2^n)(th_1) -> ... -> SU(2^n)(th_L) -> <Z_{n-1}>
For L = 1 this is exactly the paper's circuit (tfcore.Circuit). Encoding gate e = l*n + q carries prefactor
alpha_{l,q}; the accessible spectrum is {sum_e t_e alpha_e : t in {-1,0,1}^E}, E = n*L.
"""
import itertools, numpy as np, jax, jax.numpy as jnp, optax
jax.config.update("jax_enable_x64", True)
from tfcore import pauli_basis, hadamard_n, zsigns

# ----------------------------------------------------------------------------- circuit
class LayeredCircuit:
    def __init__(self, n, L):
        self.n, self.L, self.d = n, L, 2 ** n
        P = pauli_basis(n)
        self.np_ = P.shape[0]
        self.Pre, self.Pim = jnp.real(P), jnp.imag(P)
        self.H = hadamard_n(n)
        self.z = jnp.asarray(zsigns(n))                      # (d, n)
        self.zout = self.z[:, n - 1]

    def su(self, th):
        A = jax.lax.complex(-jnp.tensordot(th, self.Pim, axes=1), jnp.tensordot(th, self.Pre, axes=1))
        return jax.scipy.linalg.expm(A)

    def f(self, x, alpha, th):
        """x: (N,), alpha: (L, n), th: (L+1, 4^n-1) -> (N,) real."""
        Us = jax.vmap(self.su)(th)                            # (L+1, d, d)
        psi = jnp.broadcast_to(Us[0][:, 0], (x.shape[0], self.d))
        def layer(psi, inp):
            a, U = inp
            ph = -0.5 * x[:, None] * (self.z @ a)[None, :]
            psi = (psi @ self.H) * jax.lax.complex(jnp.cos(ph), jnp.sin(ph))
            psi = (psi @ self.H) @ U.T
            return psi, None
        psi, _ = jax.lax.scan(layer, psi, (alpha, Us[1:]))
        return jnp.sum((jnp.abs(psi) ** 2) * self.zout[None, :], axis=1)

    def n_theta(self):
        return (self.L + 1) * self.np_

# ----------------------------------------------------------------------------- encodings
def init_alpha(enc, n, L, trainable=True):
    """unary: all 1 (trainable: tiny symmetric jitter, +-0.01, to break the exact degeneracy as in the paper);
    binary: 2^e; ternary: 3^e, with gate index e = l*n + q."""
    E = n * L
    e = np.arange(E)
    if enc == "unary":
        a = np.ones(E)
        if trainable and E > 1:
            a = a + 0.02 * (e / (E - 1) - 0.5)
    elif enc == "binary":
        a = 2.0 ** e
    elif enc == "ternary":
        a = 3.0 ** e
    else:
        raise ValueError(enc)
    return a.reshape(L, n)

def reach(enc, E):
    return {"unary": E, "binary": 2 ** E - 1, "ternary": (3 ** E - 1) // 2}[enc]

def redundancy_int(betas):
    """Eigen-redundancy R(omega) (spectator-weighted) for integer prefactors: product of z^-b + 2 + z^b.
    Returns dict omega -> R for omega >= 0."""
    betas = [int(round(b)) for b in betas]
    poly = {0: 1}
    for b in betas:
        new = {}
        for w, c in poly.items():
            for t, m in ((-1, 1), (0, 2), (1, 1)):
                new[w + t * b] = new.get(w + t * b, 0) + c * m
        poly = new
    return {w: c for w, c in poly.items() if w >= 0}

# ----------------------------------------------------------------------------- lines
def _sums(alpha):
    T = np.array(list(itertools.product([-1, 0, 1], repeat=len(alpha))), dtype=float)
    return T @ np.asarray(alpha, float), T

def nearest_lines(alpha_flat, targets, max_enum=10, max_mitm=22):
    """Distance from each target to the nearest accessible line, and (if enumerable) that line's digit pattern.
    Full enumeration for E <= max_enum; meet-in-the-middle (no patterns) for E <= max_mitm; else NaN."""
    a = np.asarray(alpha_flat, float).ravel(); E = len(a); targets = np.asarray(targets, float)
    if E <= max_enum:
        nu, T = _sums(a)
        i = np.argmin(np.abs(nu[None, :] - targets[:, None]), axis=1)
        return np.abs(nu[i] - targets), T[i].astype(int), nu[i]
    if E <= max_mitm:
        h = E // 2
        A, _ = _sums(a[:h]); B, _ = _sums(a[h:]); B = np.sort(B)
        out = []
        for w in targets:
            r = w - A
            j = np.clip(np.searchsorted(B, r), 1, len(B) - 1)
            out.append(np.min(np.minimum(np.abs(B[j] - r), np.abs(B[j - 1] - r))))
        return np.array(out), None, None
    return np.full(len(targets), np.nan), None, None

def ls_placement(P, delta, w=None):
    """Least-squares lever placement: residual gaps after the best prefactor move Delta alpha
    minimising sum_i w_i (delta_i - t_i . Delta alpha)^2."""
    P = np.asarray(P, float); delta = np.asarray(delta, float)
    W = np.ones(len(delta)) if w is None else np.sqrt(np.asarray(w, float) / np.max(w))
    sol = np.linalg.lstsq(W[:, None] * P, W * delta, rcond=None)[0]
    return delta - P @ sol

def line_recovery(F, X, freqs, coef):
    """Per target line: fraction of its (scaled) cos/sin coefficients recovered by the model output F on X.
    rec_i = 1 - |c_hat_i - c_i|^2 / |c_i|^2 (1 = perfect, 0 = absent, < 0 = wrong)."""
    B = [np.ones_like(X)]
    for w in freqs:
        B += [np.cos(w * X), np.sin(w * X)]
    B = np.stack(B, 1)
    ch = np.linalg.lstsq(B, F, rcond=None)[0][1:].reshape(-1, 2)
    c = np.asarray(coef, float).reshape(-1, 2)
    return 1 - np.sum((ch - c) ** 2, 1) / np.sum(c ** 2, 1)

# ----------------------------------------------------------------------------- targets
def make_target(X, freqs, amps, phases):
    """h = sum A_i cos(w_i x + phi_i), min-max scaled to [-1, 1]. Returns y and the scaled (cos, sin)
    coefficients of every line: A cos(wx + phi) = A cos(phi) cos(wx) - A sin(phi) sin(wx)."""
    freqs, amps, phases = map(np.asarray, (freqs, amps, phases))
    h = sum(A * np.cos(w * X + p) for w, A, p in zip(freqs, amps, phases))
    lo, hi = h.min(), h.max(); s = 2.0 / (hi - lo)
    y = s * (h - lo) - 1
    coef = np.stack([s * amps * np.cos(phases), -s * amps * np.sin(phases)], 1)
    return y, coef

def split(N, seed, frac=0.8):
    idx = np.random.default_rng(seed).permutation(N)
    k = int(frac * N)
    return idx[:k], idx[k:]

def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)

# ----------------------------------------------------------------------------- training
_cache = {}
def make_trainer(circ, steps, snap_every, lr=1e-3, batch=40, train_alpha=True):
    """vmap'd + jit'd Adam trajectory with parameter snapshots every `snap_every` steps.
    train(key, xtr, ytr, alpha0, th0) -> (alpha, th, alpha_snaps, th_snaps, loss_snaps)."""
    key_ = (circ.n, circ.L, steps, snap_every, lr, batch, train_alpha)
    if key_ in _cache:
        return _cache[key_]
    assert steps % snap_every == 0
    n_snap = steps // snap_every
    opt = optax.adam(lr)
    mask = 1.0 if train_alpha else 0.0

    def loss_fn(p, xb, yb):
        return jnp.mean((circ.f(xb, p["alpha"], p["th"]) - yb) ** 2)

    def train(key, xtr, ytr, alpha0, th0):
        p = {"alpha": alpha0, "th": th0}
        s = opt.init(p)
        idx = jax.random.randint(key, (n_snap, snap_every, batch), 0, xtr.shape[0])
        def step(carry, ib):
            p, s = carry
            l, g = jax.value_and_grad(loss_fn)(p, xtr[ib], ytr[ib])
            g = {**g, "alpha": g["alpha"] * mask}
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), l
        def chunk(carry, ibs):
            carry, ls = jax.lax.scan(step, carry, ibs)
            return carry, (carry[0]["alpha"], carry[0]["th"], jnp.mean(ls))
        (p, s), (asn, tsn, lsn) = jax.lax.scan(chunk, (p, s), idx)
        return p["alpha"], p["th"], asn, tsn, lsn
    fn = jax.jit(jax.vmap(train))
    _cache[key_] = fn
    return fn

def make_alpha_grad(circ):
    k = ("grad", circ.n, circ.L)
    if k not in _cache:
        def g(alpha, th, x, y):
            return jax.grad(lambda a: jnp.mean((circ.f(x, a, th) - y) ** 2))(alpha)
        _cache[k] = jax.jit(jax.vmap(g))
    return _cache[k]

def make_eval(circ):
    k = ("eval", circ.n, circ.L)
    if k not in _cache:
        _cache[k] = jax.jit(jax.vmap(circ.f, in_axes=(None, 0, 0)))
    return _cache[k]

def init_theta(circ, seeds):
    return jnp.asarray(np.stack([np.random.default_rng(1000 + s).uniform(0, 2 * np.pi, (circ.L + 1, circ.np_))
                                 for s in seeds]))

def train_runs(circ, X, Y, splits, alpha0, seeds, warmup, steps, train_alpha=True, snap_every=None, lr=1e-3):
    """One arm for R runs. Phase 1 (if warmup>0): theta only. Phase 2: `steps` steps (alpha trainable if
    train_alpha) with snapshots. Returns dict of numpy arrays:
      alpha, th (final), alpha_snaps/th_snaps (R, n_snap, ...), snap_steps, g0 (alpha gradient at the start
      of phase 2, full batch), alpha_start/th_start."""
    R = Y.shape[0]
    tr = np.stack([s[0] for s in splits])
    xtr = jnp.asarray(X[tr]); ytr = jnp.asarray(np.take_along_axis(Y, tr, 1))
    th = init_theta(circ, seeds)
    a = jnp.asarray(alpha0, dtype=jnp.float64)
    keys = jax.random.split(jax.random.PRNGKey(int(seeds[0]) + 11), R)
    if warmup > 0:
        t1 = make_trainer(circ, warmup, warmup, lr=lr, train_alpha=False)
        a, th, *_ = t1(keys, xtr, ytr, a, th)
    g0 = np.asarray(make_alpha_grad(circ)(a, th, xtr, ytr))
    se = snap_every or steps
    t2 = make_trainer(circ, steps, se, lr=lr, train_alpha=train_alpha)
    keys2 = jax.random.split(jax.random.PRNGKey(int(seeds[0]) + 23), R)
    af, thf, asn, tsn, lsn = t2(keys2, xtr, ytr, a, th)
    return dict(alpha=np.asarray(af), th=np.asarray(thf), alpha_snaps=np.asarray(asn), th_snaps=np.asarray(tsn),
                loss_snaps=np.asarray(lsn), snap_steps=se * np.arange(1, steps // se + 1),
                g0=g0, alpha_start=np.asarray(a), th_start=np.asarray(th))
