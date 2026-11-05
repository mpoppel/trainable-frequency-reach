"""Pure-JAX statevector simulator + training harness for trainable-frequency (TF) circuits.

Circuit (matches the paper's synthetic setup, Fig. su3Q):
    |0..0> -> SU(2^n)(theta0) -> RX(alpha_j x) on every wire j -> SU(2^n)(theta1) -> <Z_{n-1}>
SpecialUnitary convention follows PennyLane: U(theta) = exp(i * sum_m theta_m P_m), P_m the
Pauli words over 'IXYZ' in lexicographic order with the identity removed, wire 0 leftmost.

Domain: x in [-D*pi, D*pi] with D periods; frequencies keep the integer convention, so the
ternary grid {1,3,9,...} still covers every integer, but the Rayleigh resolution is 1/D.
"""
import itertools, numpy as np, jax, jax.numpy as jnp, optax
jax.config.update("jax_enable_x64", True)

_P1 = {"I": np.eye(2), "X": np.array([[0, 1], [1, 0]]),
       "Y": np.array([[0, -1j], [1j, 0]]), "Z": np.diag([1., -1.])}

def pauli_basis(n):
    mats = []
    for w in itertools.product("IXYZ", repeat=n):
        if all(c == "I" for c in w):
            continue
        m = np.array([[1.0]])
        for c in w:
            m = np.kron(m, _P1[c])
        mats.append(m)
    return jnp.asarray(np.stack(mats), dtype=jnp.complex128)

def hadamard_n(n):
    h = np.array([[1, 1], [1, -1]]) / np.sqrt(2)
    H = np.array([[1.0]])
    for _ in range(n):
        H = np.kron(H, h)
    return jnp.asarray(H, dtype=jnp.complex128)

def zsigns(n):
    """z[b, j] = +1/-1 eigenvalue of Z_j on basis state b (wire 0 = most significant bit)."""
    b = np.arange(2 ** n)
    return np.stack([1 - 2 * ((b >> (n - 1 - j)) & 1) for j in range(n)], 1).astype(float)

class Circuit:
    """f(x) = <phi(x)| U1^dag Z_{n-1} U1 |phi(x)>,  phi(x) = Enc(x) U0 |0>."""
    def __init__(self, n):
        self.n, self.d = n, 2 ** n
        self.P = pauli_basis(n)
        self.np_ = self.P.shape[0]                      # 4^n - 1 params per SU block
        self.Pre, self.Pim = jnp.real(self.P), jnp.imag(self.P)
        self.H = hadamard_n(n)
        self.z = jnp.asarray(zsigns(n))                 # (d, n)
        self.Zlast = jnp.diag(self.z[:, n - 1]).astype(jnp.complex128)

    def su(self, th):
        # A = i * sum_m th_m P_m, assembled from real parts so that real parameters are never
        # implicitly promoted to complex (avoids JAX's ComplexWarning in the backward pass).
        A = jax.lax.complex(-jnp.tensordot(th, self.Pim, axes=1), jnp.tensordot(th, self.Pre, axes=1))
        return jax.scipy.linalg.expm(A)

    def f(self, x, alpha, th0, th1):
        """x: (N,), alpha: (n,), th*: (4^n-1,). Returns (N,) real."""
        U0, U1 = self.su(th0), self.su(th1)
        psi1 = U0[:, 0]                                  # U0 |0>
        a = self.H @ psi1                                # into X eigenbasis
        lam = self.z @ alpha                             # RX(a x) = H exp(-i a x Z/2) H
        ph = -0.5 * x[:, None] * lam[None, :]
        b = a[None, :] * jax.lax.complex(jnp.cos(ph), jnp.sin(ph))      # (N, d)
        Meff = self.H @ (U1.conj().T @ self.Zlast @ U1) @ self.H
        return jnp.real(jnp.einsum("nd,de,ne->n", b.conj(), Meff, b))

# ----------------------------------------------------------------------- data
def grid_x(D, pts_per_period=100):
    return np.linspace(-D * np.pi, D * np.pi, int(pts_per_period * D))

def fourier_target(x, freqs, a, b, c0=0.0):
    h = c0 + sum(ai * np.cos(w * x) + bi * np.sin(w * x) for w, ai, bi in zip(freqs, a, b))
    lo, hi = h.min(), h.max()
    return 2 * (h - lo) / (hi - lo) - 1                 # MinMaxScaler to [-1, 1]

def split(N, seed, frac=0.8):
    idx = np.random.default_rng(seed).permutation(N)
    k = int(frac * N)
    return idx[:k], idx[k:]

# ----------------------------------------------------------------------- training
def make_trainer(circ, steps=5000, lr=1e-3, batch=40, train_alpha=True, log_every=0):
    """Returns a jit'd, vmap-able function train(key, x_tr, y_tr, alpha0, th0, th1) ->
    (alpha, th0, th1, loss_trace). One full Adam trajectory per call."""
    opt = optax.adam(lr)
    mask = 1.0 if train_alpha else 0.0

    def loss_fn(p, xb, yb):
        return jnp.mean((circ.f(xb, p["alpha"], p["th0"], p["th1"]) - yb) ** 2)

    def train(key, x_tr, y_tr, alpha0, th0, th1):
        p = {"alpha": alpha0, "th0": th0, "th1": th1}
        s = opt.init(p)
        idx = jax.random.randint(key, (steps, batch), 0, x_tr.shape[0])
        def step(carry, ib):
            p, s = carry
            l, g = jax.value_and_grad(loss_fn)(p, x_tr[ib], y_tr[ib])
            g = {**g, "alpha": g["alpha"] * mask}
            u, s = opt.update(g, s, p)
            return (optax.apply_updates(p, u), s), l
        (p, s), ls = jax.lax.scan(step, (p, s), idx)
        return p["alpha"], p["th0"], p["th1"], ls
    return jax.jit(jax.vmap(train))

def r2(y, yhat):
    return 1 - np.sum((y - yhat) ** 2) / np.sum((y - y.mean()) ** 2)

def spectrum(alpha):
    """Accessible positive frequencies sum_j t_j alpha_j, t in {-1,0,1}^n."""
    T = np.array(list(itertools.product([-1, 0, 1], repeat=len(alpha))))
    w = np.abs(T @ np.asarray(alpha))
    return np.unique(np.round(w, 9))

def gaps(alpha, targets):
    sp = spectrum(alpha)
    return np.array([np.min(np.abs(sp - t)) for t in targets])

def init_thetas(circ, seeds):
    rngs = [np.random.default_rng(1000 + s) for s in seeds]
    th0 = jnp.asarray(np.stack([r.uniform(0, 2 * np.pi, circ.np_) for r in rngs]))
    th1 = jnp.asarray(np.stack([r.uniform(0, 2 * np.pi, circ.np_) for r in rngs]))
    return th0, th1

def train_arrays(X, Y, splits):
    tr = np.stack([s[0] for s in splits])
    return jnp.asarray(X[tr]), jnp.asarray(np.take_along_axis(Y, tr, 1))

def make_alpha_grad(circ):
    """Full-batch gradient dL/dalpha, vmapped over runs: (alpha, th0, th1, xtr, ytr) -> (R, n)."""
    def g(alpha, th0, th1, x, y):
        return jax.grad(lambda a: jnp.mean((circ.f(x, a, th0, th1) - y) ** 2))(alpha)
    return jax.jit(jax.vmap(g))

def run_batch(circ, trainer, X, Y, splits, alpha0s, seeds, return_traces=False,
              th0=None, th1=None, return_params=False):
    """X: (N,) shared grid; Y: (R, N) targets; splits: list of (tr, te); alpha0s: (R, n).
    th0/th1: optional (R, 4^n-1) starting ansatz parameters (default: U[0, 2pi] from seeds)."""
    te = [s[1] for s in splits]
    xtr, ytr = train_arrays(X, Y, splits)
    R = Y.shape[0]
    if th0 is None:
        th0, th1 = init_thetas(circ, seeds)
    keys = jax.random.split(jax.random.PRNGKey(int(seeds[0]) + 7), R)
    a, t0, t1, ls = trainer(keys, xtr, ytr, jnp.asarray(alpha0s, dtype=jnp.float64), th0, th1)
    out = []
    fv = jax.jit(circ.f)
    for r in range(R):
        yhat = np.asarray(fv(jnp.asarray(X[te[r]]), a[r], t0[r], t1[r]))
        out.append(dict(r2=r2(Y[r, te[r]], yhat), alpha=np.asarray(a[r]),
                        final_loss=float(ls[r, -200:].mean())))
    res = (out,)
    if return_traces:
        res += (np.asarray(ls),)
    if return_params:
        res += ((a, t0, t1),)
    return res[0] if len(res) == 1 else res
