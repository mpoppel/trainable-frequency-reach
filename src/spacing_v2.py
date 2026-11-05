"""Grid spacing, redesigned (ledger M7 / decision D5(b)).

Problem with the original experiment (p2_7): targets were drawn in [1, 6] for every spacing g, so for g >= 1.5 several
target lines share their nearest grid line (8 to 70 of 96), some have the constant term as nearest line (up to 26 of
96 at g = 4), and every run has rank P <= 2. The drop in R^2 at wide spacings therefore mixes reach with a shortage of
usable lines.

Redesign. For each spacing g the three target lines sit in three DISTINCT grid cells m*g, m in 1..13, chosen so that
  * the digit patterns of the three nearest lines have rank 3 (exact placement possible for every offset),
  * no target is nearest to the constant term and every target is at least one step from zero frequency,
  * targets are at least 1.2 steps apart,
and each target is displaced from its cell centre by a fraction u in (-1/2, 1/2) of the spacing, so the start distance
|u| g is spread up to g/2 steps. The fractions u and the phases are the same for every g (same target index), so the
spacings differ only in the geometry. Paper circuit, three qubits, prefactors (g, 3g, 9g); arms cold / warm / fixed.

Baselines on the g = 1 targets (band 13), prefactors fixed, four qubits:
  * 'over' : over-complete fixed grid, spacing 0.5 step, 0.5*(1, 3, 9, 27)  (band 20),
  * 'int4' : integer fixed grid (1, 3, 9, 27)                              (band 40, the extra qubit alone).

Usage:  python spacing_v2.py [--quick]   (results in results_spacing_v2/, resumable)
"""
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import p2exps as P                                                   # noqa: E402

GS = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)
NT = 32
T = 3
MIN_SEP = 1.2


def digits(m):
    """Balanced-ternary digits (3 digits) of an integer |m| <= 13."""
    d = []
    for _ in range(3):
        r = ((m + 1) % 3) - 1
        d.append(r)
        m = (m - r) // 3
    return d


def draw_targets(g, nt=NT):
    """Targets for spacing g; fractions u and phases depend only on the target index."""
    base = np.random.default_rng(P._seed("spacing_v2 fractions"))
    fracs = base.uniform(-0.5, 0.5, (nt, T))
    phases = base.uniform(0, 2 * np.pi, (nt, T))
    rng = np.random.default_rng(P._seed(f"spacing_v2 cells g={g}"))
    m_min = int(np.ceil((1.0 + g / 2) / g))             # whole cell at least one step from zero
    cells = np.arange(max(1, m_min), 14)
    min_dm = 1 + MIN_SEP / g                            # (|dm| - 1) g >= MIN_SEP for any offsets
    out = []
    while len(out) < nt:
        i = len(out)
        m = np.sort(rng.choice(cells, T, replace=False))
        if np.min(np.diff(m)) < min_dm:
            continue
        if np.linalg.matrix_rank(np.array([digits(int(k)) for k in m], float)) < 3:
            continue
        w = m * g + fracs[i] * g
        order = np.argsort(w)
        out.append((w[order], np.ones(T), phases[i][order]))
    return out


def main(quick=False, res="spacing"):
    P.RES = res + "_quick" if quick else res
    if quick:
        P.configure(STEPS=60, WARM=20, NT=2)
    nt = 2 if quick else NT
    for g in (GS[:2] if quick else GS):
        tg = draw_targets(g, nt)
        P.run_chunk("sp2", f"g{g}", 3, 1, f"tscaled{g}", tg,
                    meta=dict(spacing=g, reach=P.reach_of(f"tscaled{g}", 3)))
    tg1 = draw_targets(1.0, nt)
    P.run_chunk("sp2", "base_over", 4, 1, "tscaled0.5", tg1, arms=("fixed",),
                meta=dict(spacing=0.5, reach=P.reach_of("tscaled0.5", 4), baseline="over-complete fixed"))
    P.run_chunk("sp2", "base_int4", 4, 1, "tscaled1.0", tg1, arms=("fixed",),
                meta=dict(spacing=1.0, reach=P.reach_of("tscaled1.0", 4), baseline="integer fixed, 4 qubits"))
    print("done; results in", P.RES)


if __name__ == "__main__":
    main("--quick" in sys.argv)
