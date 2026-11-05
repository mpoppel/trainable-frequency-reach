"""References for the number of placed target lines (Section 6.4): from the start geometry of each P2-2 run,
  ls       target lines placed by the least-squares prefactor change of Section 6.2 (column pred_ls of the runs),
  ceiling  the largest number of target lines that one prefactor change with |d alpha_j| <= B places,
counting target lines that start at least TOL from their nearest grid line and end within TOL of it.
The ceiling is the maximum number of slabs |p_i . x - delta_i| <= TOL containing a common point of the box; it is
attained at a vertex of the arrangement, so all vertices (k of the slab and box boundary planes) are enumerated."""
import glob, itertools
import numpy as np, pandas as pd
from p2core import _sums

TOL, B = 0.1, 2.0


def ceiling(P, delta):
    k = P.shape[1]; elig = np.abs(delta) >= TOL; Pe, de = P[elig], delta[elig]
    if not len(Pe):
        return 0
    A = [p for p in Pe for _ in (1, -1)] + [np.eye(k)[j] for j in range(k) for _ in (1, -1)]
    b = [d + s * TOL for d in de for s in (1, -1)] + [s * B for _ in range(k) for s in (1, -1)]
    A, b, best = np.array(A), np.array(b), 0
    for S in itertools.combinations(range(len(A)), k):
        M = A[list(S)]
        if abs(np.linalg.det(M)) < 1e-9:
            continue
        x = np.linalg.solve(M, b[list(S)])
        if np.all(np.abs(x) <= B + 1e-7):
            best = max(best, int((np.abs(Pe @ x - de) <= TOL + 1e-7).sum()))
    return best


def table(res="coupling"):
    rows = []
    for f in sorted(glob.glob(f"{res}/p2_2/k*_T*.lines.csv")):
        d = pd.read_csv(f); k = int(d.k.iloc[0]); m = int(f.split("_T")[1].split(".")[0])
        nu, Tm = _sums(3.0 ** np.arange(k)); Tm = np.asarray(Tm, float)
        for tgt, q in d.groupby("target"):
            g = q[q.arm == q.arm.iloc[0]]; x = g.freq.values
            j = np.array([np.argmin(np.abs(nu - xi)) for xi in x])
            row = dict(k=k, m=m, target=tgt, ceiling=ceiling(Tm[j], x - nu[j]),
                       ls=int(((g.gap_start >= TOL) & (g.pred_ls < TOL)).sum()))
            for arm, qa in q.groupby("arm"):
                row[f"placed_{arm}"] = int(((qa.gap_start >= TOL) & (qa.gap_final < TOL)).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def patterns_and_chance(res="coupling", nsim=300, seed=0):
    """Placed target lines of the trained arms of P2-10 (equal amplitudes; the same runs as P2-2 for shared k, m),
    split by whether the final nearest model line has the digit pattern t_i of the initially nearest one ('own') or
    another pattern ('other'), and compared with chance: the own-pattern placements of the same prefactor change with
    its components permuted and their signs flipped at random (same sizes, random direction). Same rule as above:
    a line counts if it starts at least TOL from its nearest model line and ends within TOL."""
    rng = np.random.default_rng(seed); rows = []
    for f in sorted(glob.glob(f"{res}/p2_10/equal_k*_T*.runs.csv")):
        R = pd.read_csv(f); L = pd.read_csv(f.replace(".runs.", ".lines."))
        for _, r in R[R.arm != "fixed"].iterrows():
            a0 = np.array(r.alpha_start.split(), float); a1 = np.array(r.alpha_final.split(), float); da = a1 - a0
            nu0, T0 = _sums(a0); nu1, T1 = _sums(a1); T0 = np.asarray(T0, float)
            w = L[(L.arm == r.arm) & (L.target == r.target)].sort_values("line").freq.values
            i0 = np.array([np.argmin(np.abs(nu0 - x)) for x in w]); i1 = np.array([np.argmin(np.abs(nu1 - x)) for x in w])
            P, d = T0[i0], w - nu0[i0]; elig = np.abs(d) >= TOL
            placed = elig & (np.abs(nu1[i1] - w) < TOL); same = np.all(T0[i0] == np.asarray(T1, float)[i1], axis=1)
            sims = [int((elig & (np.abs(d - P @ (rng.permutation(da) * rng.choice([-1, 1], len(da)))) < TOL)).sum())
                    for _ in range(nsim)]
            ls = np.linalg.lstsq(P, d, rcond=None)[0]
            rows.append(dict(k=int(r.k), m=int(r.m), arm=r.arm, target=int(r.target), eligible=int(elig.sum()),
                             placed=int(placed.sum()), placed_own=int((placed & same).sum()),
                             placed_other=int((placed & ~same).sum()), chance_own=float(np.mean(sims)),
                             shift_trained=float(np.median(np.abs(P @ da))), shift_ls=float(np.median(np.abs(P @ ls)))))
    return pd.DataFrame(rows)
