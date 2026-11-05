"""Experiments for the TMLR 8954 revision: resolution-step stress tests (E0-E5) and the
amplitude warm-up (E6).
Every function caches its CSV in results/ and returns a DataFrame."""
import os, time, itertools, numpy as np, pandas as pd
import jax.numpy as jnp
from tfcore import (Circuit, make_trainer, run_batch, grid_x, fourier_target, split,
                    gaps)

RES = "single_line"

ARMS_4 = {  # name: (alpha0, trainable)
    "Fixed Unary": ([1.0, 1.0, 1.0], False),
    "Trainable Unary": ([1.01, 1.02, 1.03], True),
    "Fixed Ternary": ([1.0, 3.0, 9.0], False),
    "Trainable Ternary": ([1.0, 3.0, 9.0], True),
}

_trainers = {}
def trainer(n, train_alpha, steps, lr=1e-3):
    k = (n, train_alpha, steps, lr)
    if k not in _trainers:
        _trainers[k] = (Circuit(n), make_trainer(Circuit(n), steps=steps, lr=lr,
                                                  train_alpha=train_alpha))
    return _trainers[k]

def _cached(name, fn, force=False):
    path = os.path.join(RES, name)
    if os.path.exists(path) and not force:
        return pd.read_csv(path)
    t = time.time(); df = fn(); df.to_csv(path, index=False)
    print(f"[{name}] {len(df)} rows in {time.time()-t:.0f}s")
    return df

def _targets(X, freqs_list, rng, c0=True):
    Y = []
    for fr in freqs_list:
        T = len(fr)
        Y.append(fourier_target(X, fr, rng.uniform(0, 1, T), rng.uniform(0, 1, T),
                                rng.uniform() if c0 else 0.0))
    return np.stack(Y)

# ------------------------------------------------------------------ E0: basin vs domain
def projection_landscape(omega_t, alphas, D, pts=400):
    """Idealised best-response loss: residual of cos(omega_t x) after least-squares
    projection onto span{1, cos(a x), sin(a x)} on [-D pi, D pi] (normalised)."""
    x = np.linspace(-D*np.pi, D*np.pi, int(pts*D)); h = np.cos(omega_t*x)
    out = []
    for a in alphas:
        B = np.stack([np.ones_like(x), np.cos(a*x), np.sin(a*x)], 1)
        coef, *_ = np.linalg.lstsq(B, h, rcond=None)
        out.append(np.mean((h - B @ coef)**2) / np.mean(h**2))
    return np.array(out)

def e0_transport(domains, deltas, omega_t=5.3, seeds=8, steps=7000, force=False):   # cold: 7000 joint steps (equal budget)
    """Single-qubit TF circuit SU(2)-RX(alpha x)-SU(2), target cos(omega_t x),
    alpha0 = omega_t - delta0. Does joint Adam (paper protocol) move alpha home?"""
    def fn():
        c, tr = trainer(1, True, steps)
        rows = []
        for D in domains:
            X = grid_x(D)
            Y0 = fourier_target(X, [omega_t], [1.0], [0.0])
            for d0 in deltas:
                R = seeds
                Y = np.tile(Y0, (R, 1)); spl = [split(len(X), s) for s in range(R)]
                out = run_batch(c, tr, X, Y, spl, np.full((R, 1), omega_t - d0), list(range(R)))
                for s, o in enumerate(out):
                    rows.append(dict(D=D, delta0=d0, seed=s, r2=o["r2"],
                                     final_gap=abs(o["alpha"][0] - omega_t)))
        return pd.DataFrame(rows)
    return _cached("e0_transport.csv", fn, force)

# ------------------------------------------------------------------ E1: Omega_2 four arms
def e1_omega2(domains, n_targets=10, n_seeds=10, steps=5000,
              target_sets=None, force=False):
    target_sets = target_sets or {"Omega2 {11,11.2,13}": [11, 11.2, 13],
                                  "on-grid control {11,12,13}": [11, 12, 13]}
    def fn():
        rows = []
        for D in domains:
            X = grid_x(D)
            for tname, fr in target_sets.items():
                rng = np.random.default_rng(42)
                Yt = _targets(X, [fr]*n_targets, rng)
                Y = np.repeat(Yt, n_seeds, 0)
                runs = [(t, s) for t in range(n_targets) for s in range(n_seeds)]
                spl = [split(len(X), 100*t + s) for t, s in runs]
                for arm, (a0, trn) in ARMS_4.items():
                    c, tr = trainer(3, trn, steps)
                    out = run_batch(c, tr, X, Y, spl, np.tile(a0, (len(runs), 1)),
                                    [100*t + s for t, s in runs])
                    for (t, s), o in zip(runs, out):
                        g = gaps(o["alpha"], fr)
                        rows.append(dict(D=D, target_set=tname, arm=arm, target=t, seed=s,
                                         r2=o["r2"], max_gap=g.max(),
                                         **{f"gap_{w}": gi for w, gi in zip(fr, g)},
                                         **{f"alpha{j}": v for j, v in enumerate(o["alpha"])}))
                print(f"  E1 D={D} {tname} done")
        return pd.DataFrame(rows)
    return _cached("e1_omega2.csv", fn, force)

# ------------------------------------------------------------------ E2: offset sweep
def e2_offsets(domains, mus, n_targets=5, n_seeds=4, steps=5000, force=False):
    base = np.array([1.0, 1.2, 3.0])
    def fn():
        rows = []
        for D in domains:
            X = grid_x(D)
            for mu in mus:
                rng = np.random.default_rng(int(10*mu) + 7)
                shifts = rng.normal(mu, 1.0, n_targets)
                frs = [np.abs(base + s) for s in shifts]
                Yt = _targets(X, frs, rng); Y = np.repeat(Yt, n_seeds, 0)
                runs = [(t, s) for t in range(n_targets) for s in range(n_seeds)]
                spl = [split(len(X), 100*t + s) for t, s in runs]
                for arm, (a0, trn) in ARMS_4.items():
                    c, tr = trainer(3, trn, steps)
                    out = run_batch(c, tr, X, Y, spl, np.tile(a0, (len(runs), 1)),
                                    [100*t + s for t, s in runs])
                    for (t, s), o in zip(runs, out):
                        rows.append(dict(D=D, mu=mu, arm=arm, target=t, seed=s, r2=o["r2"],
                                         max_gap=gaps(o["alpha"], frs[t]).max()))
            print(f"  E2 D={D} done")
        return pd.DataFrame(rows)
    return _cached("e2_offsets.csv", fn, force)

# ------------------------------------------------------------------ E3: random-frequency grid
def draw_random_target(k, beta, gamma, rng, T=3):
    wmax = (3**k - 1) // 2
    n = np.arange(1, wmax + 1); p = n.astype(float)**(-beta); p /= p.sum()
    ints = rng.choice(n, size=T, replace=False, p=p)
    w = ints + rng.uniform(-0.5, 0.5, T)
    a = rng.uniform(0, 1, T) * w**(-gamma/2); b = rng.uniform(0, 1, T) * w**(-gamma/2)
    return w, a, b

def e3_random(domains, ks=(3, 4), betas=(0, 1, 2), gammas=(0, 1, 2), runs=10,
              steps=5000, force=False):
    def fn():
        rows = []
        for D in domains:
            for k in ks:
                wmax = (3**k - 1) // 2
                N = int(max(512, 4*(wmax + 1)) * D)
                X = np.linspace(-D*np.pi, D*np.pi, N)
                arms = {"Trainable Ternary": ([3.0**j for j in range(k)], True),
                        "Fixed Ternary": ([3.0**j for j in range(k)], False),
                        "Trainable Unary": ([1.0]*k, True)}
                for beta, gamma in itertools.product(betas, gammas):
                    rng = np.random.default_rng(1000*k + 10*beta + gamma)
                    tg = [draw_random_target(k, beta, gamma, rng) for _ in range(runs)]
                    Y = np.stack([fourier_target(X, w, a, b) for w, a, b in tg])
                    spl = [split(N, s) for s in range(runs)]
                    for arm, (a0, trn) in arms.items():
                        c, tr = trainer(k, trn, steps)
                        out = run_batch(c, tr, X, Y, spl, np.tile(a0, (runs, 1)), list(range(runs)))
                        for s, o in enumerate(out):
                            rows.append(dict(D=D, k=k, beta=beta, gamma=gamma, arm=arm, run=s,
                                             r2=o["r2"], max_gap=gaps(o["alpha"], tg[s][0]).max()))
                print(f"  E3 D={D} k={k} done")
        return pd.DataFrame(rows)
    return _cached("e3_random.csv", fn, force)

# ------------------------------------------------------------------ E4: base ablation
def e4_bases(domains, bases=(1, 2, 3, 4, 5), n_targets=10, n_seeds=5, steps=5000, force=False):
    fr = [11, 11.2, 13]
    def fn():
        rows = []
        for D in domains:
            X = grid_x(D); rng = np.random.default_rng(42)
            Yt = _targets(X, [fr]*n_targets, rng); Y = np.repeat(Yt, n_seeds, 0)
            runs = [(t, s) for t in range(n_targets) for s in range(n_seeds)]
            spl = [split(len(X), 100*t + s) for t, s in runs]
            c, tr = trainer(3, True, steps)
            for b in bases:
                a0 = [1.0, 1.0, 1.0] if b == 1 else [float(b)**j for j in range(3)]
                out = run_batch(c, tr, X, Y, spl, np.tile(a0, (len(runs), 1)),
                                [100*t + s for t, s in runs])
                for (t, s), o in zip(runs, out):
                    rows.append(dict(D=D, base=b, target=t, seed=s, r2=o["r2"],
                                     max_gap=gaps(o["alpha"], fr).max()))
        return pd.DataFrame(rows)
    return _cached("e4_bases.csv", fn, force)

# ------------------------------------------------------------------ E5: random prefactor init
def e5_random_init(domains, n_targets=10, n_seeds=10, steps=5000, force=False):
    fr = [11, 11.2, 13]
    def fn():
        rows = []
        for D in domains:
            X = grid_x(D); rng = np.random.default_rng(42)
            Yt = _targets(X, [fr]*n_targets, rng); Y = np.repeat(Yt, n_seeds, 0)
            runs = [(t, s) for t in range(n_targets) for s in range(n_seeds)]
            spl = [split(len(X), 100*t + s) for t, s in runs]
            a0 = np.random.default_rng(7).uniform(1, 9, (len(runs), 3))
            c, tr = trainer(3, True, steps)
            out = run_batch(c, tr, X, Y, spl, a0, [100*t + s for t, s in runs])
            for (t, s), o in zip(runs, out):
                rows.append(dict(D=D, target=t, seed=s, r2=o["r2"],
                                 max_gap=gaps(o["alpha"], fr).max()))
        return pd.DataFrame(rows)
    return _cached("e5_random_init.csv", fn, force)

# ------------------------------------------------------------------ E6: amplitude warm-up
from tfcore import init_thetas, train_arrays, make_alpha_grad
_grads = {}
def alpha_grad(n):
    if n not in _grads:
        _grads[n] = make_alpha_grad(Circuit(n))
    return _grads[n]

def two_phase(n, X, Y, splits, alpha0s, seeds, warmup, steps, return_start=False):
    """Phase 1: train theta only for `warmup` steps (alpha frozen). Then measure the
    full-batch alpha gradient, then train jointly for `steps` steps (fresh Adam state).
    warmup=0 is the paper's cold joint protocol. Returns (out, grad_at_joint_start)."""
    c = Circuit(n)
    th0, th1 = init_thetas(c, seeds)
    a = jnp.asarray(alpha0s, dtype=jnp.float64)
    if warmup > 0:
        _, tr1 = trainer(n, False, warmup)
        _, (a, th0, th1) = run_batch(c, tr1, X, Y, splits, a, seeds, th0=th0, th1=th1,
                                     return_params=True)
    xtr, ytr = train_arrays(X, Y, splits)
    g = np.asarray(alpha_grad(n)(a, th0, th1, xtr, ytr))
    _, tr2 = trainer(n, True, steps)
    out = run_batch(c, tr2, X, Y, splits, a, seeds, th0=th0, th1=th1)
    if return_start:
        return out, g, (np.asarray(a), th0, th1)
    return out, g

def e6_warmup_single(domains=(1, 4), steps_off=(0.1, 0.3, 0.5, 0.7, 0.9, 1.1, 1.3, 1.5, 1.7),
                     omegas=(5.0, 5.3), seeds=16, warmups=(0, 500, 2000), total=7000, force=False):
    """Single-qubit TF circuit, target cos(omega x + phase) with a random phase per seed.
    Line starts `s` resolution steps from the target (s/D in frequency units), on either side.
    Arms: cold (paper protocol) vs amplitude warm-up. Records whether the alpha gradient at the
    start of joint training points toward the target, and whether the line arrives."""
    def fn():
        rows = []
        for D in domains:
            X = grid_x(D)
            for om in omegas:
                for so in steps_off:
                    for side in (-1, 1):
                        a0 = om - side * so / D
                        rng = np.random.default_rng(int(1000*so) + int(10*om) + D)
                        ph = rng.uniform(0, 2*np.pi, seeds)
                        Y = np.stack([fourier_target(X, [om], [np.cos(p)], [-np.sin(p)]) for p in ph])
                        spl = [split(len(X), s) for s in range(seeds)]
                        for W in warmups:
                            arm = "cold" if W == 0 else f"warm-up {W}"
                            out, g = two_phase(1, X, Y, spl, np.full((seeds, 1), a0),
                                               list(range(seeds)), W, total - W)   # equal total budget: W + joint = total
                            for s, o in enumerate(out):
                                rows.append(dict(D=D, omega=om, steps_off=so, side=side, arm=arm, seed=s,
                                                 toward=bool(-g[s, 0] * (om - a0) > 0),
                                                 final_gap_steps=abs(o["alpha"][0] - om) * D,
                                                 home=bool(abs(o["alpha"][0] - om) * D < 0.05),
                                                 r2=o["r2"]))
            print(f"  E6a D={D} done")
        return pd.DataFrame(rows)
    return _cached("e6_warmup_single.csv", fn, force)

def _line_directions(alpha, g, targets):
    """For each target, the nearest accessible positive line nu = t.alpha and its velocity
    t.(-g) under the alpha gradient. Returns fraction of targets whose line moves toward them."""
    T = np.array(list(itertools.product([-1, 0, 1], repeat=len(alpha))))
    nu = T @ alpha; keep = nu > 1e-9; T, nu = T[keep], nu[keep]
    ok = []
    for w in targets:
        i = np.argmin(np.abs(nu - w))
        if abs(nu[i] - w) < 1e-6:
            continue                                  # already exactly on target
        ok.append((T[i] @ (-g)) * (w - nu[i]) > 0)
    return np.mean(ok) if ok else np.nan

def e6_warmup_random(D=1, ks=(3, 4), betas=(0, 1, 2), gammas=(0, 1, 2), runs=10,
                     warmup=2000, steps=5000, force=False):
    """Appendix-D random-frequency targets on the paper's domain [-pi, pi] (one step per unit).
    Arms: Trainable Ternary cold vs warm-up, Fixed Ternary reference."""
    def fn():
        rows = []
        X0 = None
        for k in ks:
            wmax = (3**k - 1) // 2
            N = int(max(512, 4*(wmax + 1)) * D)
            X = np.linspace(-D*np.pi, D*np.pi, N)
            a0 = np.array([3.0**j for j in range(k)])
            for beta, gamma in itertools.product(betas, gammas):
                rng = np.random.default_rng(1000*k + 10*beta + gamma)
                tg = [draw_random_target(k, beta, gamma, rng) for _ in range(runs)]
                Y = np.stack([fourier_target(X, w, a, b) for w, a, b in tg])
                spl = [split(N, s) for s in range(runs)]
                seeds = list(range(runs))
                for arm, W in [("TT cold", 0), (f"TT warm-up {warmup}", warmup)]:
                    out, g = two_phase(k, X, Y, spl, np.tile(a0, (runs, 1)), seeds, W, steps)
                    for s, o in enumerate(out):
                        rows.append(dict(D=D, k=k, beta=beta, gamma=gamma, arm=arm, run=s, r2=o["r2"],
                                         lines_toward=_line_directions(a0, g[s], tg[s][0]),
                                         max_gap=gaps(o["alpha"], tg[s][0]).max()))
                c, tr = trainer(k, False, steps)
                out = run_batch(c, tr, X, Y, spl, np.tile(a0, (runs, 1)), seeds)
                for s, o in enumerate(out):
                    rows.append(dict(D=D, k=k, beta=beta, gamma=gamma, arm="FT", run=s, r2=o["r2"],
                                     lines_toward=np.nan, max_gap=gaps(o["alpha"], tg[s][0]).max()))
            print(f"  E6b k={k} done")
        return pd.DataFrame(rows)
    return _cached("e6_warmup_random.csv", fn, force)


# ------------------------------------------------------------------ E6c: amplitude/phase logging
import jax
_fv = {}
def line_coeffs(alpha, th0, th1, X):
    """Single-qubit model f(x) = c0 + B cos(alpha x) + C sin(alpha x) (exact). Returns (R, 3)."""
    if "f1" not in _fv:
        c = Circuit(1); _fv["f1"] = jax.jit(jax.vmap(c.f, in_axes=(None, 0, 0, 0)))
    F = np.asarray(_fv["f1"](jnp.asarray(X), jnp.asarray(alpha), th0, th1))
    out = []
    for r in range(F.shape[0]):
        a = float(alpha[r, 0])
        Bm = np.stack([np.ones_like(X), np.cos(a*X), np.sin(a*X)], 1)
        out.append(np.linalg.lstsq(Bm, F[r], rcond=None)[0])
    return np.array(out)

def best_fit_coeffs(alpha, Y, X):
    """Best-response line: least-squares fit of each target onto span{1, cos(alpha x), sin(alpha x)}."""
    out = []
    for r in range(Y.shape[0]):
        a = float(alpha[r, 0])
        Bm = np.stack([np.ones_like(X), np.cos(a*X), np.sin(a*X)], 1)
        out.append(np.linalg.lstsq(Bm, Y[r], rcond=None)[0])
    return np.array(out)

def e6c_amplitudes(domains=(1, 4), steps_off=(0.5, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5),
                   omegas=(5.0, 5.3), seeds=16, warmups=(0, 500, 2000, 10000), steps=5000, force=False):
    """E6a plus the model line's amplitude and phase at the start of joint training.
    Phase reference: the target cos(omega x + phi) = cos(phi) cos(omega x) - sin(phi) sin(omega x),
    i.e. unit direction e_phi = (cos phi, -sin phi) in (cos, sin) coefficients.
      a_in      in-phase amplitude of the model line, (B, C) . e_phi
      a_in_best same for the best-response line (least-squares fit of the target at this alpha)
      a_resid   a_in - a_in_best   (leftover in-phase amplitude; theory: rescue iff > 0 beyond 1 step)
      dist_best |(B, C) - (B*, C*)| / |(B*, C*)| at the target's own amplitude scale
    All amplitudes are divided by the target's line amplitude after min-max scaling."""
    def fn():
        rows = []
        for D in domains:
            X = grid_x(D)
            for om in omegas:
                for so in steps_off:
                    for side in (-1, 1):
                        a0 = om - side * so / D
                        rng = np.random.default_rng(int(1000*so) + int(10*om) + D)
                        ph = rng.uniform(0, 2*np.pi, seeds)
                        Y = np.stack([fourier_target(X, [om], [np.cos(p)], [-np.sin(p)]) for p in ph])
                        A_t = 0.5 * (Y.max(1) - Y.min(1))                  # target line amplitude after scaling
                        spl = [split(len(X), s) for s in range(seeds)]
                        for W in warmups:
                            arm = "cold" if W == 0 else f"warm-up {W}"
                            out, g, (a, t0, t1) = two_phase(1, X, Y, spl, np.full((seeds, 1), a0),
                                                            list(range(seeds)), W, steps, return_start=True)
                            cm = line_coeffs(a, t0, t1, X); cb = best_fit_coeffs(a, Y, X)
                            for s, o in enumerate(out):
                                e = np.array([np.cos(ph[s]), -np.sin(ph[s])])
                                ain, ainb = cm[s, 1:] @ e / A_t[s], cb[s, 1:] @ e / A_t[s]
                                rows.append(dict(
                                    D=D, omega=om, steps_off=so, side=side, arm=arm, warmup=W, seed=s,
                                    toward=bool(-g[s, 0] * (om - a0) > 0),
                                    home=bool(abs(o["alpha"][0] - om) * D < 0.05),
                                    final_gap_steps=abs(o["alpha"][0] - om) * D, r2=o["r2"],
                                    a_in=ain, a_in_best=ainb, a_resid=ain - ainb,
                                    a_quad=(cm[s, 1:] @ np.array([e[1], -e[0]])) / A_t[s],
                                    amp=np.hypot(*cm[s, 1:]) / A_t[s], amp_best=np.hypot(*cb[s, 1:]) / A_t[s],
                                    dist_best=np.linalg.norm(cm[s, 1:] - cb[s, 1:]) / A_t[s],
                                    c0=cm[s, 0]))
            print(f"  E6c D={D} done")
        return pd.DataFrame(rows)
    return _cached("e6c_amplitudes.csv", fn, force)
