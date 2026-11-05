"""Section 3 numerics for a real line d + A cos(nu x + phi) against cos(omega x + psi) on [-T, T] (closed form, T = 1).

reach_table(): Table (real line), columns 'reach' and 'barrier'.
  reach   : first stationary point of the best-response loss l*(nu) (minimised over d, A, phi) beyond the target, in steps,
            over 18 target phases; both sides of the target (only the far side from zero frequency for targets < 2 steps).
  barrier : zero of the fixed-amplitude field (d = 0) between 1 and 2.1 steps, over 18 target x 72 model phases and
            A in {0.25, 0.5, 1}, for |cos(phi - psi)| >= 0.2 and >= 0.5.
"""
import numpy as np
from scipy.optimize import brentq

def s(z):
    z = np.asarray(z, float)
    return np.where(np.abs(z) < 1e-12, 1.0, np.sin(z) / np.where(z == 0, 1, z))

def cc(a, al, b, be):
    """(1/2T) int cos(a x + al) cos(b x + be) dx on [-1, 1]."""
    return 0.5 * (np.cos(al - be) * s(a - b) + np.cos(al + be) * s(a + b))

def loss_fixed(nu, W, psi, d, A, phi):
    return (d * d + A * A * cc(nu, phi, nu, phi) + cc(W, psi, W, psi) + 2 * d * A * np.cos(phi) * s(nu)
            - 2 * d * np.cos(psi) * s(W) - 2 * A * cc(nu, phi, W, psi))

def loss_br(nu, W, psi):
    """Best response over d and over the cos/sin coefficients (exact least squares in the 3 basis functions)."""
    G = np.array([[1, s(nu), 0], [s(nu), cc(nu, 0, nu, 0), 0], [0, 0, cc(nu, -np.pi / 2, nu, -np.pi / 2)]])
    b = np.array([np.cos(psi) * s(W), cc(nu, 0, W, psi), cc(nu, -np.pi / 2, W, psi)])
    return cc(W, psi, W, psi) - b @ np.linalg.solve(G, b)

def first_stationary(f, start, direction, h=1e-4, umax=3.0 * np.pi):
    """First zero of f' when moving from start in direction (+1/-1) (in u units)."""
    g = lambda u: (f(u + h) - f(u - h)) / (2 * h)
    u = start + direction * 1e-3; prev = g(u)
    while abs(u - start) < umax:
        un = u + direction * 0.01; gn = g(un)
        if np.sign(gn) != np.sign(prev):
            return brentq(g, min(u, un), max(u, un))
        u, prev = un, gn
    return np.nan

def reach_table(targets=(1.3, 2.3, 3.3, 5.3, 10.3, 21.2, 53.3), n_psi=18, n_phi=72, amps=(0.25, 0.5, 1.0)):
    rows = []
    for t in targets:
        W = t * np.pi
        psis = np.linspace(0, np.pi, n_psi, endpoint=False)
        reach = []
        for psi in psis:
            f = lambda u: loss_br(W - u, W, psi)                    # u = W - nu; u < 0 is the far side
            for side in (-1, 1):
                if t - 2.0 <= 0.02 and side == 1:               # near side would cross zero frequency
                    continue
                r = first_stationary(f, 0.0, side)
                reach.append(abs(r) / np.pi)
        bars = {0.2: [], 0.5: []}
        P, F = np.meshgrid(psis, np.linspace(0, 2 * np.pi, n_phi, endpoint=False), indexing="ij")
        P, F = P.ravel()[:, None], F.ravel()[:, None]
        gf = np.linspace(1.0, 3.0, 8001)                           # gap in steps, scanned outward from one step
        for side in (-1, 1):
            nu = (t + side * gf)[None, :]
            if (nu <= 0.02).any():
                continue
            for A in amps:
                L = loss_fixed(np.pi * nu, W, P, 0.0, A, F)
                g = np.gradient(L, axis=-1); ch = np.sign(g[:, :-1]) != np.sign(g[:, 1:])
                z = np.where(ch.any(-1), gf[np.argmax(ch, -1)], np.nan)
                k = np.abs(np.cos(F - P)).ravel()
                for thr in bars:
                    bars[thr].extend(z[k >= thr].tolist())
        bars = {k: np.array(v) for k, v in bars.items()}
        rows.append(dict(target=t, reach_lo=min(reach), reach_hi=max(reach),
                         bar02_lo=np.nanmin(bars[0.2]), bar02_hi=np.nanmax(bars[0.2]), bar05_lo=np.nanmin(bars[0.5]), bar05_hi=np.nanmax(bars[0.5])))
    return rows
