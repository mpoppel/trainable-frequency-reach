"""Builds the four section notebooks of the supplementary material (run from the supplement root):

    python tools/build_notebooks.py

Every experiment cell is cached: it runs only if its result files are missing (or FORCE is set), so the notebooks
reproduce every table, figure and number from the shipped results in minutes, and rerun an experiment from scratch
when its results are deleted.
"""
import json
import nbformat as nbf

FIGCELLS = json.load(open("tools/figcells.json"))     # figure cells of the original figure notebook (schematic, e0, warm-up, init)

SETUP = r"""import os, sys, json, glob, warnings
from pathlib import Path
SUPP = next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / "src" / "tfcore.py").exists())   # supplement root
sys.path.insert(0, str(SUPP / "src"))
(SUPP / "results").mkdir(exist_ok=True); os.chdir(SUPP / "results")      # every module writes relative to results/
FIG = SUPP / "figures"; FIG.mkdir(exist_ok=True)
QUICK = False      # True: a smoke test with tiny budgets, written to *_quick folders (not the paper numbers)
FORCE = False      # True: rerun experiments even if their results exist
warnings.filterwarnings("ignore")
from style import *                                                       # paper figure style and helpers
from scipy.stats import fisher_exact, wilcoxon, binomtest
pd.set_option("display.width", 200)

def missing(*paths):
    return FORCE or not all(Path(p).exists() for p in paths)
print("supplement root:", SUPP, "\npython:", sys.executable)"""


def nb(cells, path):
    n = nbf.v4.new_notebook()
    n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "md" else nbf.v4.new_code_cell(c[1]) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, path)
    print("wrote", path, len(cells), "cells")


# ===================================================================================================== Section 4 (theory)
S3 = [
("md", r"""# Section 4: theory, numerical checks

Closed-form numbers quoted in Section 4 and Appendix B, Figures 1 and 2a, and the interval-arithmetic certificates of the
computer-assisted step of Proposition 3(a). The Lean proofs are in `lean/` (see `lean/README.md`)."""),
("code", SETUP),
("md", "## Side lobes and the best-response speed (Proposition 2, Remark 2)"),
("code", r"""import numpy as np
from scipy.optimize import brentq
sinc = lambda z: np.sinc(z / np.pi); dsinc = lambda z: (z * np.cos(z) - np.sin(z)) / z**2
uk = [brentq(lambda u: np.tan(u) - u, k * np.pi + 1e-6, k * np.pi + np.pi / 2 - 1e-9) for k in range(1, 9)]
print("side lobes u_k / pi (steps):", np.round(np.array(uk) / np.pi, 3))
uu = np.linspace(1e-6, np.pi, 200001); sp = np.abs(sinc(uu) * dsinc(uu))
print(f"best-response speed |sinc sinc'| maximal at {uu[sp.argmax()]/np.pi:.2f} steps")
for st in (0.5, 0.75, 0.9, 1.0):
    print(f"  at {st} steps: {np.abs(sinc(st*np.pi)*dsinc(st*np.pi))/sp.max():.0%} of the maximum")"""),
("md", "## Constants of Lemma 2 and the barrier condition of Proposition 3(b)"),
("code", r"""z = np.linspace(uk[0], 5, 200001); print(f"max |sinc'| on (u1, 5]: {np.abs(dsinc(z)).max():.4f}")
print(f"sinc'(4.3) = {dsinc(4.3):.4f}, sinc'(4.7) = {dsinc(4.7):.4f}")
gam = lambda z: (z + 1) / z**2
def delta_fix(W, A, d=0.0): return gam(2 * W - 5) + A * gam(2 * W - 10) + 2 * abs(d) * gam(W - 5)
for A in (1e-6, 1.0):
    W = brentq(lambda W: delta_fix(W, A) - 0.096, 5.5, 60)
    print(f"delta_fix < 0.096 needs omega_bar > {W:.1f} ({W/np.pi:.1f} steps) for d = 0, A = {A:g}, |kappa| = 1")"""),
("md", "## Table 3 (real line): reach with best-response amplitude and constant, barrier with fixed amplitude"),
("code", r"""import realline as RL
tab = pd.DataFrame(RL.reach_table()).round(2); print(tab.to_string(index=False))
tab.to_csv("realline_table.csv", index=False)"""),
("md", r"""## Interval-arithmetic certificates (Proposition 3(a), computer-assisted step)

Needs `python-flint`. The even part ($N_0$, constant included, $\pi\le\bar\omega\le8\pi$) takes the longest."""),
("code", r"""RUN_CERT = False      # set True to run both certificates (minutes to hours on a laptop)
if RUN_CERT:
    import subprocess
    for f in ("certify_signcond_odd.py", "certify_signcond_even.py"):
        print(subprocess.run([sys.executable, str(SUPP / "lean" / f)], capture_output=True, text=True).stdout[-2000:])"""),
("md", "## Figure 1 (`fig1_schematic.pdf`)"),
("code", FIGCELLS["3"]),
]

# ===================================================================================================== Section 5
S4 = [
("md", r"""# Section 5: from one line to the grid

5.1 single-line experiments (resolution step and side lobes, warm-up, barrier crossings, optimiser, targets near zero
frequency, shot noise); 5.2 grid spacing; 5.3 grid versus random initialisation, the setting following Jaderberg et al.,
misspecified band and classical baselines (Appendix G). Cached results are read from `results/`; delete a result folder
(or set `FORCE`) to rerun that experiment."""),
("code", SETUP),
("md", "## 5.1 Resolution step and side lobes (Figure 2b)"),
("code", r"""import exps
exps.RES = "single_line_quick" if QUICK else "single_line"; os.makedirs(exps.RES, exist_ok=True)
e0 = exps.e0_transport(domains=[1, 4, 10], deltas=[0.05, 0.1, 0.2, 0.3, 0.5, 0.7],
                       **({"seeds": 2, "steps": 300} if QUICK else {}))
R0 = Path(exps.RES)"""),
("code", FIGCELLS["5"]),
("md", "## 5.1 Starting direction and warm-up (Figure 3, Table 5)"),
("code", r"""wu = exps.e6_warmup_single(**({"seeds": 4, "total": 800, "warmups": (0, 300)} if QUICK else {}))
w = wu[wu.steps_off.between(0.29, 0.91)]
for arm in sorted(w.arm.unique()):
    a = w[(w.arm == arm) & (w.D == 1)].home; b = w[(w.arm == arm) & (w.D == 4)].home
    p = fisher_exact([[a.sum(), len(a) - a.sum()], [b.sum(), len(b) - b.sum()]])[1]
    print(f"{arm:14s} arrival 0.3-0.9 steps: D=1 {a.mean():.0%} ({len(a)})  D=4 {b.mean():.0%} ({len(b)})  Fisher p={p:.1g}")"""),
("code", FIGCELLS["7"]),
("code", r"""# direction vs phase over all warm-up lengths incl. 10 000 steps (Section 5.1: 97.7% of 3072 runs; Appendix D:
# distance of the amplitude to its best fit after 0, 500, 2000, 10 000 warm-up steps)
e6c = exps.e6c_amplitudes(**({"seeds": 4, "steps": 500, "warmups": (0, 300), "steps_off": (0.5, 1.1)} if QUICK else {}))
lobe = e6c[e6c.steps_off < 1.43]                     # starts inside the first side lobe
agree = (lobe.toward == (lobe.a_in > 0))
print(f"starts toward the target iff in phase: {agree.sum()}/{len(lobe)} = {agree.mean():.1%}")
print("mean distance of the coefficients to their best fit at half a step, by warm-up:")
print(e6c[e6c.steps_off == 0.5].groupby("warmup").dist_best.mean().round(2).to_string())"""),
("md", "## 5.1 Barrier crossings (Appendix D): reproduce the 11 arrivals, then restart them with one assumption restored"),
("code", r"""import m6_barrier as M6
M6.OUT = "barrier_quick" if QUICK else "barrier"
if not QUICK and missing(f"{M6.OUT}/m6_variants.csv"):
    M6.main()                                        # about an hour on a laptop CPU
if not QUICK and missing(f"{M6.OUT}/m6_population.csv"):
    M6.population_check()
if not QUICK:
    V = pd.read_csv(f"{M6.OUT}/m6_variants.csv")
    print("arrived under the original protocol:", int(V[V.variant == 'V0 adam_mb'].arrived.sum()), "of", V[V.variant == 'V0 adam_mb'].shape[0])
    print(V.pivot_table(index=["D", "omega", "steps_off", "side", "W", "seed", "holds_0"], columns="variant", values="final_gap").round(2).to_string())
    print(V[V.variant == "V0 adam_mb"][["D", "W", "seed", "holds_0", "pull_0", "delta_0", "A_0", "cos_0"]].round(4).to_string(index=False))
    print(pd.read_csv(f"{M6.OUT}/m6_population.csv").round(4).to_string(index=False))"""),
("md", "## 5.1 Robustness: optimiser, targets near zero frequency, shot noise (Appendix D)"),
("code", r"""import extra_exps as X
X.OUT = "single_line_extra_quick" if QUICK else "single_line_extra"
if not QUICK:
    if missing(f"{X.OUT}/optimiser.csv"):  X.part_C()
    if missing(f"{X.OUT}/near_zero.csv"):  X.part_B()
    if missing(f"{X.OUT}/shot_noise.csv"): X.part_D()
    C = pd.read_csv(f"{X.OUT}/optimiser.csv"); C["o"] = C.opt + " " + C.lr.astype(str)
    print(C.pivot_table(index=["arm", "o"], columns="off", values="arrived").round(2).to_string())
    c = C[(C.arm == "cold") & (C.opt == "adam")]
    same = (c.pivot_table(index=["off", "side", "seed"], columns="lr", values="arrived").nunique(axis=1) == 1).mean()
    print(f"cold, Adam: same outcome at every learning rate for {same:.0%} of configurations; stalled lines inside the lobe end at",
          c[~c.arrived & (c.off < 1.43)].final.quantile([.05, .95]).round(2).tolist())
    B = pd.read_csv(f"{X.OUT}/near_zero.csv")
    print(B.pivot_table(index="om_steps", columns=["arm", "off"], values="arrived").round(2).to_string())
    print("omega = 0.25: |alpha| at the end, IQR", B[B.om_steps == 0.25].final_alpha.abs().quantile([.25, .75]).round(2).tolist())
    Dn = pd.read_csv(f"{X.OUT}/shot_noise.csv"); Dn["arr"] = Dn.final < 0.05
    print(Dn.groupby(["off", "shots"]).agg(arr=("arr", "mean"), final_med=("final", "median"), tail_sd=("tail_sd", "median")).round(4).to_string())"""),
("md", "## 5.2 Grid spacing (Figure 4, Appendix D)"),
("code", r"""import spacing_v2 as SP, p2exps as P
SRES = "spacing_quick" if QUICK else "spacing"
SP.main(quick=QUICK, res="spacing")                  # resumable: finished chunks are skipped
P.RES = SRES; runs, lines = P.load("sp2"); lines["arr"] = (lines.gap_final < 0.1).astype(int)
g = runs[runs.chunk.str.startswith("g")]
print(g.groupby(["spacing", "arm"]).r2.median().unstack().round(3))
for arm in ("cold", "warm"):
    for lo, hi in ((0, .75), (.75, 1), (1, 1.5), (1.5, 2)):
        q = lines[(lines.arm == arm) & (lines.spacing >= 1.5) & (lines.gap_start >= lo) & (lines.gap_start < hi)]
        lo_, hi_ = wilson(q.arr.sum(), len(q))
        print(f"{arm} g>=1.5, {lo}-{hi} steps: {q.arr.sum()}/{len(q)} = {q.arr.mean():.2f} [{lo_:.2f}, {hi_:.2f}]")"""),
("code", r"""# fit split by start distance (Section 5.2): runs with all three target lines within one step vs at least one beyond
far = lines[lines.chunk.str.startswith("g")].groupby(["spacing", "arm", "target"]).gap_start.max().gt(1).rename("far").reset_index()
gf = g.merge(far, on=["spacing", "arm", "target"]); gf = gf[gf.arm != "fixed"]
print(gf.groupby(["far", "arm", "spacing"]).r2.median().unstack([0, 1]).round(3).to_string())"""),
("code", r"""import statsmodels.formula.api as smf
L = lines[lines.chunk.str.startswith("g")]
for arm in ("cold", "warm"):
    s = L[(L.arm == arm) & (L.spacing >= 1.5)]
    for lab, q in (("all", s), ("<0.75", s[s.gap_start < .75]), (">=0.75", s[s.gap_start >= .75])):
        m = smf.logit("arr ~ gap_start + spacing", data=q).fit(disp=0); ci = m.conf_int().loc["spacing"]
        print(f"{arm} {lab:7s} n={len(q)} spacing coef {m.params.spacing:.2f} [{ci[0]:.2f}, {ci[1]:.2f}] p={m.pvalues.spacing:.3g}")
P2 = runs[runs.chunk.isin(["g1.0", "base_over", "base_int4"])].pivot_table(index="target", columns=["chunk", "arm"], values="r2")
for b in ("base_over", "base_int4"):
    for a in ("cold", "warm"):
        x = P2[("g1.0", a)] - P2[(b, "fixed")]
        print(f"g=1 {a} - {b}: median {x.median():+.4f}, {int((x > 0).sum())}/{len(x)} positive, Wilcoxon p={wilcoxon(x).pvalue:.2g}")
for lab, x in (("4 qubits: half-step fixed - integer fixed", P2[("base_over", "fixed")] - P2[("base_int4", "fixed")]),
               ("integer fixed: 4 qubits - 3 qubits", P2[("base_int4", "fixed")] - P2[("g1.0", "fixed")])):
    print(f"{lab}: median {x.median():+.4f}, {int((x > 0).sum())}/{len(x)} positive, Wilcoxon p={wilcoxon(x).pvalue:.2g}")"""),
("code", r"""import dense_long as DL
DL.OUT = SRES
if not QUICK and missing(f"{SRES}/dense_long.csv"):
    DL.main()                                        # dense grids, three times the budget
if not QUICK:
    d = pd.read_csv(f"{SRES}/dense_long.csv")
    for (gg, arm), q in d.groupby(["spacing", "arm"]):
        base = 7000 if arm == "cold" else 5000; b, e = q[f"gap@{base}"], q[f"gap@{3*base}"]; na = q[b >= 0.1]
        print(f"g={gg} {arm}: arrival {(b<0.1).mean():.2f} -> {(e<0.1).mean():.2f}; not arrived: median gap "
              f"{na[f'gap@{base}'].median():.3f} -> {na[f'gap@{3*base}'].median():.3f}, closer by >0.02: {((na[f'gap@{base}']-na[f'gap@{3*base}'])>0.02).mean():.2f}")"""),
("code", r"""# Figure 4 (fig_e7_spacing.pdf)
base = runs[runs.chunk.str.startswith("base_")]
fig, ax = plt.subplots(1, 2, figsize=(W, 1.9))
a = ax[0]; off = {'fixed': -0.03, 'cold': 0, 'warm': 0.03}
for arm in ARMS:
    q = g[g.arm == arm].groupby('spacing').r2.quantile([.25, .5, .75]).unstack(); x = q.index.values / 2 + off[arm]
    a.errorbar(x, q[0.5], yerr=[q[0.5] - q[0.25], q[0.75] - q[0.5]], color=COL[arm], marker=MRK[arm], ls=LST[arm],
               capsize=1.5, elinewidth=0.7, capthick=0.7, label=LAB[arm])
for ch, mk, lab in (('base_over', 'x', r'fixed, $4$ qubits, $g=1/2$'), ('base_int4', '+', r'fixed, $4$ qubits, $g=1$')):
    iqr_bars(a, 0.5 + (0.06 if ch == 'base_over' else 0.1), base[base.chunk == ch].r2, '0.2', mk, label=lab)
steps_axes(a); a.set(xlabel=r'worst start distance $g/2$ (steps)', ylabel=r'held-out $R^2$', title='(a) Fit against grid spacing')
a.legend(frameon=False, loc='lower left', fontsize=6)
b = ax[1]; Lb = L.copy(); Lb['arrived'] = Lb.gap_final < 0.1
bins = np.arange(0, 2.01, 0.25); Lb['bin'] = pd.cut(Lb.gap_start, bins); mid = {iv: iv.mid for iv in Lb.bin.cat.categories}
for arm, dx in (('cold', -0.02), ('warm', 0.02)):
    for sel, mfc, ls, lab in ((Lb.spacing >= 1.5, None, LST[arm], fr'{arm}, $g\geq1.5$'), (Lb.spacing <= 1, 'white', 'none', fr'{arm}, $g\leq1$')):
        q = Lb[(Lb.arm == arm) & sel].groupby('bin', observed=True).arrived.apply(share).unstack(); q = q[q.n >= 5]
        share_bars(b, [mid[i] + dx for i in q.index], q, COL[arm], MRK[arm], ls=ls, mfc=mfc, label=lab)
steps_axes(b); b.set(xlabel='start distance of a line (steps)', ylabel=r'share within $0.1$ step at the end', ylim=(-0.03, 1.03),
                     title='(b) Arrival of single target lines')
b.legend(frameon=False, loc='lower left', fontsize=6)
fig.savefig(FIG / 'fig_e7_spacing.pdf'); plt.show()"""),
("md", "## 5.3 Grid versus random initialisation (Table 4, Figure 6)"),
("code", r"""P.RES = "init_quick" if QUICK else "init"
if QUICK: P.configure(STEPS=200, WARM=100, NT=2)
else:     P.configure(STEPS=5000, WARM=2000, NT=20)
P.p2_8_init(NS=2 if QUICK else 5, k=3)
r8, _ = P.load("p2_8"); r8 = r8[r8.k == 3] if "k" in r8 else r8
print(r8.groupby(["family", "init", "arm"]).r2.agg(median="median", mean="mean", p10=lambda s: s.quantile(.1),
      success=lambda s: (s >= .95).mean()).round(3).to_string())
r8r = r8[r8.family == "random"].assign(tid=lambda d: d.target // d.NS)  # base target; five ansatz seeds each
for arm in ("cold", "warm"):
    m = r8r[r8r.arm == arm].groupby(["tid", "init"]).r2.mean().unstack(); x = m["grid"] - m["random_reach"]
    w = wilcoxon(x)
    print(f"{arm}: grid better than random_reach on {(x > 0).sum()}/{len(x)} targets, Wilcoxon W={w.statistic:.0f}, p={w.pvalue:.1g}")"""),
("code", FIGCELLS["11"].replace("RINIT", "Path(P.RES)").replace("RBL", "Path('baselines')")),
("md", "## 5.3 The unit start in a setting following Jaderberg et al. (2024)"),
("code", r"""import m12_jaderberg as J
J.OUT = "jaderberg_quick" if QUICK else "jaderberg"
if missing(f"{J.OUT}/m12_lines{'_quick' if QUICK else ''}.csv"):
    J.main(quick=QUICK)
sfx = "_quick" if QUICK else ""
jr = pd.read_csv(f"{J.OUT}/m12_runs{sfx}.csv"); jl = pd.read_csv(f"{J.OUT}/m12_lines{sfx}.csv")
print(jr.pivot_table(index="k", columns="arm", values="mse", aggfunc="median").round(4))
jl["arr"] = jl.final < 0.1; jl["start_steps"] = jl.start.round(2)
print(jl.pivot_table(index="start_steps", columns="arm", values="arr", aggfunc=["mean", "size"]).round(2).to_string())
import ast
u = jr[jr.arm == "TF unit"].copy(); u["dev"] = u.theta.apply(lambda t: np.max(np.abs(np.array(ast.literal_eval(t)) - 1)))
print("largest prefactor change from the unit start (median, max) per k:\n", u.groupby("k").dev.agg(["median", "max"]).round(3))"""),
("md", "## Appendix G: misspecified band and classical baselines"),
("code", r"""import classical_baselines as CB
P.RES = CB.RES = "baselines_quick" if QUICK else "baselines"
P.p2_9_omega_max(NS=2 if QUICK else 5)
A9, _ = P.load("p2_9"); print(A9.groupby(["family", "chunk", "arm"]).r2.median().unstack().round(3).to_string())
for fam in ("random", "omega2"):
    rff = CB.run_rff(fam, 2 if QUICK else 5); mlp = CB.run_mlp(fam, 2 if QUICK else 5); ctf = CB.run_ctf(fam, 2 if QUICK else 5)
    ctf["ok"] = ctf.r2 >= 0.95
    print(fam, "classical trainable frequencies, success by start and far start:\n",
          ctf.groupby(["init", "arm", "far_start"]).ok.agg(["mean", "size"]).round(2).to_string())"""),
]

# ===================================================================================================== Section 6
S5 = [
("md", r"""# Section 6: several target lines

6.1 fit against target complexity (Figure 5; Appendix E, Figures 8 and 9 and the training-budget table); 6.2 placement
by the prefactors (designed geometries, Table 10); 6.3 decomposition of the starting velocity (own and mixing terms, self
term, warm-up with several lines; Figure 7, Tables 6 and 7); 6.4 number of target lines (Table 8); Appendix E: choice of
encoding and robustness (Table 9)."""),
("code", SETUP),
("code", r"""import p2exps as P
P.RES = "coupling_quick" if QUICK else "coupling"
if QUICK: P.configure(STEPS=200, WARM=100, NT=2)
else:     P.configure(STEPS=5000, WARM=2000, NT=16)"""),
("md", "## 6.2 Designed geometries (Table 10)"),
("code", r"""P.p2_1_levers()
r1, l1 = P.load("p2_1")
t = l1.groupby(["scenario"]).agg(rankP=("rankP", "first"), start=("gap_start", "median"), ls_residual=("pred_ls", "median"))
t["final_warm"] = l1[l1.arm == "warm"].groupby("scenario").gap_final.median()
for arm in ("cold", "warm"): t[f"toward_{arm}"] = l1[l1.arm == arm].groupby("scenario").toward.mean()
for arm in ("warm", "fixed"): t[f"r2_{arm}"] = r1[r1.arm == arm].groupby("scenario").r2.median()
print(t.round(3).to_string())
c = l1[(l1.arm == "warm") & l1.scenario.str.contains("conflict", case=False)]
print("conflicting geometry, final distance by amplitude ratio and line:\n",
      c.pivot_table(index="ratio", columns="line", values=["gap_final", "pred_ls_w"], aggfunc="median").round(2).to_string())"""),
("md", "## 6.3 Decomposition of the starting velocity (on the grid-spacing targets of Section 5.2)"),
("code", r"""import split_v2 as SV
SV.OUT = os.path.join("spacing", "split")
if not QUICK and missing(*[f"{SV.OUT}/g{gg}.csv" for gg in (0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0)]):
    SV.main()
S_ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{SV.OUT}/g*.csv"))])
s0 = S_[S_.when == "start"].copy(); sg = np.sign(s0.delta)
print("reconstruction error (max relative):", s0.recon_err.max())
for c_ in ("own", "v", "v_tgt"): s0[c_ + "_in"] = (np.sign(s0[c_]) == sg).astype(int)
s0["bin"] = pd.cut(s0.gap, [0, .25, .5, .75, 1, 1.43, 2.01])
print("Table 7 (own term / net velocity toward the target):\n", s0.pivot_table(index="arm", columns="bin", values=["own_in", "v_in"], observed=False).round(2).T.to_string())
n_ = s0[s0.gap < .75].copy(); n_["ratio"] = abs(n_.v_self) / abs(n_.v_tgt); n_["selfrev"] = (n_.v_tgt_in != n_.v_in).astype(int)
n_["mixshare"] = abs(n_.v - n_.own) / (abs(n_.v - n_.own) + abs(n_.own))
print("Table 6 (self vs target-driven part, lines within 0.75 steps):\n",
      n_.groupby(["spacing", "arm"]).agg(lines=("ratio", "size"), ratio=("ratio", "median"), reversed=("selfrev", "mean"),
                                       inward_tgt=("v_tgt_in", "mean"), inward_full=("v_in", "mean")).round(2).to_string())
rev = n_[n_.own_in == 1].groupby("arm").v_in.apply(lambda x: 1 - x.mean()); print("mixing reverses a correct own pull:", rev.round(2).to_dict())
r_ = n_[(n_.own_in == 1) & (n_.v_in == 0)]; print("reversals:", len(r_), " larger from the other target lines:", (abs(r_.cross_targets) > abs(r_.cross_spectators)).mean().round(2))
print("mixing share (median):", n_.groupby("arm").mixshare.median().round(2).to_dict())"""),
("code", r"""# after 100 joint steps (Appendix E, 'Warm-up with several target lines'), and arrival by starting direction
st = S_[S_.when == "start"].set_index(["spacing", "arm", "target", "line"]); ea = S_[S_.when == "early"].set_index(["spacing", "arm", "target", "line"])
j = st[["amp_line", "gap", "own", "delta"]].join(ea[["amp_line", "gap", "own", "delta"]], rsuffix="_e"); j = j[j.gap < 1].reset_index()
j["own0"] = (np.sign(j.own) == np.sign(j.delta)); j["own100"] = (np.sign(j.own_e) == np.sign(j.delta_e))
j["amp_ratio"] = j.amp_line_e / j.amp_line; j["covered"] = (j.gap - j.gap_e) / j.gap
print(j.groupby(["spacing", "arm"]).agg(lines=("gap", "size"), toward0=("own0", "mean"), toward100=("own100", "mean"),
      amp_ratio=("amp_ratio", "median"), covered=("covered", "median")).round(2).to_string())
P.RES = "spacing"; _, Lsp = P.load("sp2"); Lsp["arr"] = (Lsp.gap_final < 0.1).astype(int)
w_ = s0.merge(Lsp[["spacing", "arm", "target", "line", "arr"]], on=["spacing", "arm", "target", "line"])
print(w_[w_.gap < 1].groupby(["arm", "own_in", "v_in"]).arr.agg(["mean", "size"]).round(2).to_string())
P.RES = "coupling_quick" if QUICK else "coupling"
"""),
("code", r"""# Figure 7 (gs_forces.pdf)
fig, ax = plt.subplots(1, 2, figsize=(W, 1.8), sharey=True)
for jj, arm in enumerate(('cold', 'warm')):
    a = ax[jj]; d = s0[s0.arm == arm].copy(); d['own_toward'] = d.own_in == 1; d['net_toward'] = d.v_in == 1
    for col, ls, mfc, dx in (('own_toward', '-', None, -0.015), ('net_toward', '--', 'white', 0.015)):
        q = d.groupby('bin', observed=True)[col].apply(share).unstack()
        share_bars(a, [iv.mid + dx for iv in q.index], q, COL[arm], MRK[arm], ls=ls, mfc=mfc)
    a.axhline(0.5, color='0.8', lw=0.6); steps_axes(a)
    a.set(xlabel='start distance (steps)', ylim=(-0.03, 1.03), title=f'({"ab"[jj]}) {arm} runs')
ax[0].set_ylabel('share toward the target')
ax[1].legend(handles=[Line2D([], [], color='k', marker='o', label='own term'),
                      Line2D([], [], color='k', marker='o', mfc='white', ls='--', label='net velocity')], frameon=False, loc='lower left')
fig.savefig(FIG / 'gs_forces.pdf'); plt.show()"""),
("md", "## 6.4 Number of target lines (Table 8)"),
("code", r"""P.p2_2_nlines()
r2_, l2 = P.load("p2_2")
l2["placed"] = (l2.gap_start >= 0.1) & (l2.gap_final < 0.1)
pl = l2[l2.arm == "warm"].groupby(["k", "chunk", "target"]).placed.sum().groupby(["k", "chunk"]).median()
tab = r2_.groupby(["k", "chunk", "T", "arm"]).r2.median().unstack()[["warm", "fixed"]]
tab["placed"] = pl
dd = l2[l2.arm == "warm"].groupby(["k", "chunk", "target"])[["gap_start", "gap_final"]].mean().groupby(["k", "chunk"]).median()
print(tab.join(dd).sort_index(level=["k", "T"]).round(3).to_string())"""),
("code", r"""# references for the number of placed lines: least-squares prefactor change and the most any change (<= 2 per prefactor) places
import placement_ceiling as PC
pc = PC.table(P.RES)
print(pc.groupby(["k", "m"])[["placed_cold", "placed_warm", "ls", "ceiling"]].median().to_string())
q = pc[pc.m <= 16]
for arm in ("cold", "warm"):
    x = q[f"placed_{arm}"]
    print(f"{arm}, m <= 16: mean(placed - ls) = {(x - q.ls).mean():+.2f}; corr(placed, ls) = {np.corrcoef(x, q.ls)[0, 1]:.2f}, "
          f"corr(placed, ceiling) = {np.corrcoef(x, q.ceiling)[0, 1]:.2f}")"""),
("md", r"""## 6.1 Fit against target complexity (P2-10; Figure 5, Appendix E Figures 8 and 9)

Targets with $m$ random off-grid lines on the ternary circuits with $k=3$ and $k=4$ qubits, in three variants: equal
amplitudes (the line positions of P2-2), random amplitudes in $[0.2,1]$, and equal amplitudes with Gaussian noise
($\sigma=0.1$ on the target scaled to $[-1,1]$). For every run, besides the circuit's held-out $R^2$, the least-squares
references: least squares on all lines of the starting grid (`r2_ls_start`) and on the lines at the final prefactors
(`r2_ls_final`). On the training points these are strict upper bounds for any circuit with those lines (`r2_ls_train_*`);
on held-out points they are references, not bounds. The gain of training over the fixed grid then splits into
a spectrum part (`r2_ls_final - r2_ls_start`) and the optimisation shortfalls of both arms below their ceilings."""),
("code", r"""import time
t0 = time.time()
P.p2_10_complexity()                                   # resumable: finished chunks are skipped
print(f"P2-10 done in {time.time() - t0:.0f}s")
r10, l10 = P.load("p2_10")
fx = r10[r10.arm == "fixed"].set_index(["variant", "k", "m", "target"])
rows = []
for arm in ("cold", "warm"):
    tr = r10[r10.arm == arm].set_index(["variant", "k", "m", "target"])
    d = pd.DataFrame({"arm": arm,
                      "fixed": fx.r2, "trained": tr.r2, "ceiling_start": fx.r2_ls_start, "ceiling_final": tr.r2_ls_final,
                      "gain": tr.r2 - fx.r2, "spectrum_gain": tr.r2_ls_final - fx.r2_ls_start,
                      "shortfall_fixed": fx.r2_ls_start - fx.r2, "shortfall_trained": tr.r2_ls_final - tr.r2,
                      # training R^2: the least-squares value is a strict upper bound for any circuit with these lines
                      "train_fixed": fx.r2_train, "train_trained": tr.r2_train,
                      "train_bound_start": fx.r2_ls_train_start, "train_bound_final": tr.r2_ls_train_final})
    rows.append(d.reset_index())
D = pd.concat(rows)
med = D.groupby(["variant", "arm", "k", "m"]).median(numeric_only=True).drop(columns="target")
pd.set_option("display.max_rows", 200)
print("medians over 16 targets (held-out R^2; noise variant: against the noisy held-out points)")
print(med.round(3).to_string())
if "r2_clean" in r10:
    nz = r10[r10.variant == "noise"].groupby(["arm", "k", "m"])[["r2", "r2_clean", "r2_ls_clean_start", "r2_ls_clean_final"]].median()
    print("\nnoise variant, against the noise-free target:"); print(nz.round(3).to_string())
D.to_csv(os.path.join(P.RES, "p2_10_summary.csv"), index=False)"""),
("code", r"""# Figure: fit against the number of target lines (equal amplitudes; other variants in further figures)
def complexity_fig(var, fname):
    fig, ax = plt.subplots(1, 2, figsize=(W, 2.0), sharey=True)
    for jj, k in enumerate((3, 4)):
        a = ax[jj]; q = D[(D.variant == var) & (D.k == k)]
        w = q[q.arm == "warm"].groupby("m"); c = q[q.arm == "cold"].groupby("m")
        ms = np.array(sorted(q.m.unique()))
        a.plot(ms, w.ceiling_start.median().loc[ms], color=COL['fixed'], ls=':', marker='x', lw=0.9, label='least squares, starting grid')
        a.plot(ms, w.ceiling_final.median().loc[ms], color=COL['warm'], ls=':', marker='x', lw=0.9, label='least squares, trained lines (warm)')
        a.plot(ms, w.fixed.median().loc[ms], color=COL['fixed'], ls=LST['fixed'], marker=MRK['fixed'], lw=1, label='fixed')
        a.plot(ms, c.trained.median().loc[ms], color=COL['cold'], ls=LST['cold'], marker=MRK['cold'], lw=1, label='cold')
        a.plot(ms, w.trained.median().loc[ms], color=COL['warm'], ls=LST['warm'], marker=MRK['warm'], lw=1, label='warm')
        a.set(xscale='log', xticks=ms, xticklabels=[str(m) for m in ms], xlabel='number of target lines $m$',
              title=f'({"ab"[jj]}) $k={k}$, band $1$--${(3**k - 1)//2}$')
        a.minorticks_off()
    ax[0].set_ylabel(r'held-out $R^2$ (median)'); ax[0].legend(frameon=False, fontsize=6, loc='lower left')
    fig.savefig(FIG / fname); plt.show()
complexity_fig("equal", "fig_complexity.pdf")
for v in ("random_amp", "noise"):
    complexity_fig(v, f"fig_complexity_{v}.pdf")"""),
("code", r"""# 6.4 / Table 8: which digit patterns place the lines, and how many a random prefactor change of the same size places
PT = PC.patterns_and_chance(P.RES)
print(PT.groupby(["k", "m", "arm"])[["eligible", "placed", "placed_own", "placed_other", "chance_own", "shift_trained",
                                    "shift_ls"]].mean().round(2).to_string())"""),
("md", r"""## 6.1 Training budget (P2-11; Appendix E): is the fixed circuit's gap to least squares one of optimisation?

The first 8 equal-amplitude targets of P2-10 with $k=4$ and $m\in\{4,8,24\}$, fixed and warm arms, with 3 and 10 times the
joint budget. Factor 1 is taken from P2-10 (same targets, splits and seeds)."""),
("code", r"""import time
t0 = time.time()
if not QUICK:
    P.p2_11_budget()                                   # resumable
print(f"P2-11 done in {time.time() - t0:.0f}s")
r11, _ = P.load("p2_11")
base = r10[(r10.variant == "equal") & (r10.k == 4) & r10.m.isin([4, 8, 24]) & (r10.target < 8) & r10.arm.isin(["fixed", "warm"])].assign(factor=1)
B = pd.concat([base, r11], ignore_index=True)
B["gap_heldout"] = B.r2_ls_start.where(B.arm == "fixed", B.r2_ls_final) - B.r2
B["gap_train"] = B.r2_ls_train_start.where(B.arm == "fixed", B.r2_ls_train_final) - B.r2_train
print(B.groupby(["m", "arm", "factor"])[["r2", "r2_train", "gap_heldout", "gap_train"]].median().round(3).to_string())"""),
("md", "## Appendix E: choice of encoding and robustness (Table 9)"),
("code", r"""P.p2_3_encodings(); P.p2_6_robustness()
r3, _ = P.load("p2_3"); f3 = r3[r3.chunk.str.startswith("F3")]
print(f3[f3.arm == "warm"].pivot_table(index="E", columns="enc", values="r2", aggfunc="median").round(3).to_string())
r6, _ = P.load("p2_6"); r6["setting"] = r6.chunk.str.split("_").str[0]
print(r6[r6.arm == "warm"].pivot_table(index=["E", "enc"], columns="setting", values="r2", aggfunc="median").round(3).to_string())"""),
]

# ===================================================================================================== Section 7
S6 = [
("md", r"""# Section 7: real data (protocol v4 and amendment 1)

`results/realdata/` holds the protocols, the screen output and the circuit results. The screen downloads the
Rdatasets series at the pinned commit (network access needed once; cached in `realdata/cache_v4`)."""),
("code", SETUP),
("code", r"""for f in ("PROTOCOL_rd_v4.md", "PROTOCOL_rd_v4_amendment1.md", "selection_v4.json", "screen_v4.csv"):
    assert (SUPP / "results" / "realdata" / f).exists(), f"protocol file results/realdata/{f} is missing; copy it from the shipped results"
os.chdir(SUPP / "results" / "realdata")
import screen_v4 as SCR, rdexps_v4 as RV, analyze_rd_v4 as AN"""),
("md", "## Screen (development sets only); rerun in a subfolder and compare with the shipped selection"),
("code", r"""os.makedirs("screen_rerun", exist_ok=True); os.chdir("screen_rerun")
if missing("selection_v4.json"):
    SCR.S.CACHE = os.path.join("..", "cache_v4"); SCR.main()
new = json.load(open("selection_v4.json")); old = json.load(open(os.path.join("..", "selection_v4.json")))
print("same selection, controls and holdouts as shipped:",
      all(new[k] == old[k] for k in ("selected", "control", "screen_negatives", "holdouts")))
os.chdir(SUPP / "results" / "realdata")
sc = pd.read_csv("screen_v4.csv"); print(sc.sort_values("gain_3", ascending=False).head(8)[["series", "band_W", "R2_grid", "gain_3", "pass"]].to_string(index=False))
print("median screen gain over all series:", round(sc.gain_3.median(), 4))"""),
("md", "## Circuits: pilot (5 resamples, both configurations) and amendment 1 (20 fresh resamples, minimal circuit)"),
("code", r"""RV.SV.S.CACHE = "cache_v4"
sel = RV.load_selection()
RV.RES = "results_rd_v4"; RV.configure(RESAMPLES=5, FIRST_RESAMPLE=0)
for nm in RV.all_series(sel):
    for cfg in RV.R3.CONFIGS:
        RV.run_series(nm, cfg, sel)                  # cached per series and configuration
RV.RES = "results_rd_v4a"; RV.configure(RESAMPLES=20, FIRST_RESAMPLE=5)
for nm in RV.all_series(sel):
    RV.run_series(nm, "minimal", sel)"""),
("md", "## Analysis (tests as specified in the protocol; Table 1)"),
("code", r"""RV.configure(RESAMPLES=5, FIRST_RESAMPLE=0); AN.main("results_rd_v4")       # pilot
RV.configure(RESAMPLES=20, FIRST_RESAMPLE=5); AN.main("results_rd_v4a")      # confirmatory"""),
("md", r"""## Appendix F, exploratory (not part of the protocol): training budget on real data

The confirmatory runs compare the arms at an equal budget of 7000 steps. This reruns the fixed arm on the same resamples
(5-24), splits and ansatz seeds with three times the joint budget ($2000+3\cdot5000=17\,000$ steps), as in Section 6.1, and
compares it with the warm arm at the original budget. Set `RB_WARM = True` to also run the warm arm at 3x, and add 10 to
`RB_FACTORS` for ten times the budget (`src/rd_budget.py` can also be run from the command line)."""),
("code", r"""import rd_budget as RB
RB_FACTORS, RB_WARM = (3,), False
for f_ in RB_FACTORS:
    if not QUICK:
        RB.run(f_, ("fixed", "warm") if RB_WARM else ("fixed",))     # cached per series and arm
with pd.option_context("display.width", 250, "display.max_columns", 40):
    print(RB.table(RB_FACTORS).round(4).to_string())"""),
("md", "## Figure 10, Appendix F (`rd_summary.pdf`)"),
("code", r"""SERIES = ['forecast/gas', 'datasets/sunspot.year', 'timeSeriesDataSets/elec_ts', 'fpp2/gasoline',
          'quantreg/gasprice', 'datasets/BJsales', 'datasets/nottem']
SNAME = ['gas', 'sunspot.year', 'elec_ts', 'gasoline', 'gasprice', 'BJsales', 'nottem']
DATA = {cfg: (pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{d}/*__*.csv"))], ignore_index=True),
              pd.read_csv(f"{d}/ls_v4.csv").set_index("series"))
        for cfg, d in (("minimal", "results_rd_v4a"), ("repeated", "results_rd_v4"))}
fig, ax = plt.subplots(1, 2, figsize=(W, 2.1), sharey=True)
for k, cfg in enumerate(('minimal', 'repeated')):
    a = ax[k]; D, LS = DATA[cfg]
    for j, s in enumerate(SERIES):
        p = D[(D.series == s) & (D.config == cfg)].pivot_table(index=['resample', 'theta_seed'], columns='arm', values='r2')
        for arm, dx in (('cold', -0.15), ('warm', 0.15)):
            v = (p[arm] - p['fixed']).groupby(level='resample').mean()
            a.plot(np.full(len(v), j + dx), v, ls='none', marker=MRK[arm], color=COL[arm], mfc='none' if arm == 'cold' else COL[arm],
                   label=LAB[arm] if j == 0 else None)
            a.plot([j + dx - 0.1, j + dx + 0.1], [v.mean()] * 2, color=COL[arm], lw=1.2)
        if s != 'datasets/BJsales':
            a.plot([j], [LS.loc[s, 'LS_gain']], ls='none', marker='D', color=COL['classical'], ms=3,
                   label='least squares, three lines freed' if j == 0 else None)
    a.axhline(0, color='0.6', lw=0.6); a.axvspan(3.5, 6.5, color='0.93', lw=0, zorder=0)
    a.set(xticks=range(len(SERIES)), xlim=(-0.5, len(SERIES) - 0.5), ylim=(-0.32, 0.2),
          title=f'({"ab"[k]}) {cfg} circuit, ' + ('20 resamples' if cfg == 'minimal' else '5 resamples (pilot)'))
    a.set_xticklabels([TT(n) for n in SNAME], rotation=30, ha='right')
    a.text(1.5, 0.185, 'selected', ha='center', va='top', fontsize=6.5, color='0.35')
    a.text(5.0, 0.185, 'not selected', ha='center', va='top', fontsize=6.5, color='0.35')
ax[0].set_ylabel(r'gain over fixed grid (held-out $R^2$)'); ax[0].legend(frameon=False, loc='lower left', fontsize=6)
fig.savefig(FIG / 'rd_summary.pdf'); plt.show()"""),
]

if __name__ == "__main__":
    nb(S3, "notebooks/sec4_theory.ipynb")
    nb(S4, "notebooks/sec5_one_line_to_grid.ipynb")
    nb(S5, "notebooks/sec6_several_lines.ipynb")
    nb(S6, "notebooks/sec7_real_data.ipynb")
