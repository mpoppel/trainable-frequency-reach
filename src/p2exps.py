"""Part 2 experiments: coupling between lines, encodings, and redundancy bias.

Every experiment is split into chunks (one condition each). A finished chunk is saved to
RES/<exp>/<chunk>.runs.csv and .lines.csv and skipped on re-run, so an interrupted run resumes where it stopped.
All runs use the paper's domain [-pi, pi] (one resolution step = one frequency unit), Adam 1e-3, minibatch 40,
80/20 split, ansatz init U[0, 2pi]. Arms:
  cold  : prefactors and theta trained jointly from the start, WARM + STEPS steps (same total budget as `warm`)
  warm  : theta alone for WARM steps, then joint for STEPS steps
  fixed : prefactors frozen, theta trained for WARM + STEPS steps (same theta budget as `warm`)
"""
import os, time, itertools, zlib, numpy as np, pandas as pd, jax.numpy as jnp

def _seed(text):
    """Stable across processes (Python's str hash is randomised per run)."""
    return zlib.crc32(text.encode())
from p2core import (_sums, LayeredCircuit, init_alpha, reach, redundancy_int, nearest_lines, ls_placement,
                    line_recovery, make_target, split, r2, train_runs, make_eval)

RES = "results_p2"
CFG = dict(STEPS=5000, WARM=2000, NT=16, NPTS=256, LR=1e-3)   # notebook overrides for QUICK

def configure(**kw):
    CFG.update(kw)

ENC_LABEL = {"unary": "unary", "binary": "binary", "ternary": "ternary", "ternary2": "ternary x2"}

def label(enc):
    if enc.startswith("tscaled"):
        return f"ternary, spacing {enc[7:]}"
    if enc.startswith("ternary_rep"):
        b = int(enc[11:]); blk = ",".join(str(3 ** j) for j in range(b))
        return f"ternary ({blk}) repeated"
    return ENC_LABEL[enc]

def _rep_block(enc):
    return int(enc[11:])

def alpha_for(enc, n, L, trainable):
    if enc.startswith("tscaled"):              # ternary grid with spacing g: (g, 3g, 9g, ...)
        g = float(enc[7:])
        return (g * 3.0 ** np.arange(n * L)).reshape(L, n)
    return _alpha_for(enc, n, L, trainable)

def _alpha_for(enc, n, L, trainable):
    """Adds two repeated-ternary encodings:
    'ternary2'       : a ternary block of E/2 gates used twice (1,3,..,3^(E/2-1), 1,3,..);
    'ternary_rep<b>' : the band-sized block (1,3,..,3^(b-1)) repeated until all E gates are used
                       (last copy may be partial), e.g. ternary_rep3 with E=8 -> (1,3,9,1,3,9,1,3).
    Trainable copies get a tiny multiplicative jitter (at most 0.2%) so they can separate."""
    if enc.startswith("ternary_rep"):
        E = n * L; b = _rep_block(enc)
        e = np.arange(E); copy = e // b
        a = 3.0 ** (e % b)
        if trainable and copy.max() > 0:
            a = a * (1 + 0.002 * copy / copy.max())
        return a.reshape(L, n)
    if enc == "ternary2":
        E = n * L; h = E // 2
        a = np.concatenate([3.0 ** np.arange(h), 3.0 ** np.arange(E - h)])
        if trainable:                                   # tiny jitter so the two copies can separate
            a = a * (1 + 0.002 * np.r_[np.zeros(h), np.ones(E - h)])
        return a.reshape(L, n)
    return init_alpha(enc, n, L, trainable)

def reach_of(enc, E):
    if enc.startswith("tscaled"):
        return float(enc[7:]) * (3 ** E - 1) / 2
    if enc.startswith("ternary_rep"):
        b = _rep_block(enc); full, part = divmod(E, b)
        return full * (3 ** b - 1) // 2 + (3 ** part - 1) // 2
    if enc == "ternary2":
        h = E // 2
        return (3 ** h - 1) // 2 + (3 ** (E - h) - 1) // 2
    return reach(enc, E)

# --------------------------------------------------------------------------- caching
def _paths(exp, chunk):
    d = os.path.join(RES, exp); os.makedirs(d, exist_ok=True)
    return os.path.join(d, f"{chunk}.runs.csv"), os.path.join(d, f"{chunk}.lines.csv")

def load(exp):
    d = os.path.join(RES, exp)
    if not os.path.isdir(d):
        return pd.DataFrame(), pd.DataFrame()
    runs = [pd.read_csv(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".runs.csv")]
    lines = [pd.read_csv(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.endswith(".lines.csv")]
    return (pd.concat(runs, ignore_index=True) if runs else pd.DataFrame(),
            pd.concat(lines, ignore_index=True) if lines else pd.DataFrame())

def done(exp, chunk):
    return all(os.path.exists(p) for p in _paths(exp, chunk))

# --------------------------------------------------------------------------- generic runner
def ls_ceiling(alpha_flat, X, y, tr, te, y_clean=None, rcond=1e-10):
    """Least-squares fit of y on the full real spectrum of prefactors alpha (constant, cos and sin of every distinct
    positive line t . alpha), on the training points tr. Every circuit with these prefactors outputs a function in this
    span, so r2_ls_train is an upper bound on the training R^2 of any such circuit. On held-out points (te; against y,
    and against y_clean if given) it is the least-squares reference, not a strict bound: a circuit that fits the
    training points less closely can generalise differently."""
    nu, _ = _sums(np.asarray(alpha_flat, float).ravel())
    pos = np.unique(np.round(np.abs(nu[np.abs(nu) > 1e-9]), 12))
    Phi = np.concatenate([np.ones((len(X), 1)), np.cos(np.outer(X, pos)), np.sin(np.outer(X, pos))], 1)
    c, *_ = np.linalg.lstsq(Phi[tr], y[tr], rcond=rcond)
    f = Phi @ c
    out = dict(r2_ls=r2(y[te], f[te]), r2_ls_train=r2(y[tr], f[tr]), n_feat=Phi.shape[1])
    if y_clean is not None:
        out["r2_ls_clean"] = r2(y_clean[te], f[te])
    return out


def run_chunk(exp, chunk, n, L, enc, targets, arms=("cold", "warm", "fixed"), meta=None,
              snap_every=None, steps=None, warm=None, lr=None, predictions=None, alpha0=None,
              noise_sd=0.0, ls=False):
    """noise_sd: Gaussian noise added to the (min-max scaled) target at every point, seeded per chunk; training and
    the reported r2 use the noisy data, r2_clean the noise-free target. ls: also report the least-squares ceilings
    of the starting and final spectrum (ls_ceiling) and store the starting and final prefactors."""
    """targets: list of (freqs, amps, phases). Runs every arm on the same targets, splits and theta seeds.
    predictions: optional list (per target) of dict of per-line arrays to store with the line rows."""
    arms = tuple(a for a in arms if a in CFG.get("ONLY_ARMS", arms))
    if done(exp, chunk) or not arms:
        return
    t0 = time.time()
    steps = steps or CFG["STEPS"]; warm = CFG["WARM"] if warm is None else warm; lr = lr or CFG["LR"]
    meta = dict(meta or {})
    X = np.linspace(-np.pi, np.pi, CFG["NPTS"])
    XF = np.linspace(-np.pi, np.pi, 4096)          # fine grid: power the model puts off the target lines
    ys, coefs = zip(*[make_target(X, f, a, p) for f, a, p in targets])
    Y = np.stack(ys); R = len(targets)
    Yc = Y.copy()
    if noise_sd > 0:
        Y = Y + noise_sd * np.random.default_rng(_seed(exp + chunk)).standard_normal(Y.shape)
    seeds = list(range(R)); splits = [split(len(X), 100 + i) for i in seeds]
    circ = LayeredCircuit(n, L); E = n * L
    ev = make_eval(circ)
    run_rows, line_rows = [], []
    for arm in arms:
        trainable = arm != "fixed"
        a0 = np.asarray(alpha0, float) if alpha0 is not None else np.tile(alpha_for(enc, n, L, trainable), (R, 1, 1))
        res = train_runs(circ, X, Y, splits, a0, seeds,
                         warmup=warm if arm == "warm" else 0,
                         steps=steps + (warm if arm in ("fixed", "cold") else 0),   # equal total budget for all arms
                         train_alpha=trainable, snap_every=snap_every, lr=lr)
        F = np.asarray(ev(jnp.asarray(X), jnp.asarray(res["alpha"]), jnp.asarray(res["th"])))
        Ff = np.asarray(ev(jnp.asarray(XF), jnp.asarray(res["alpha"]), jnp.asarray(res["th"])))
        snapF, snapRec = None, None
        if snap_every:
            snapF = np.stack([np.asarray(ev(jnp.asarray(X), jnp.asarray(res["alpha_snaps"][:, j]),
                                            jnp.asarray(res["th_snaps"][:, j])))
                              for j in range(res["alpha_snaps"].shape[1])], 1)      # (R, n_snap, N)
            snapRec = [np.stack([line_recovery(snapF[r, j], X, targets[r][0], coefs[r]) for j in range(snapF.shape[1])])
                       for r in range(R)]                                                  # per run: (n_snap, T)
        for r in range(R):
            freqs, amps, _ = targets[r]
            te = splits[r][1]
            rec = line_recovery(F[r], X, freqs, coefs[r])
            a_start = res["alpha_start"][r].ravel(); a_fin = res["alpha"][r].ravel()
            g_start, pat_start, _ = nearest_lines(a_start, freqs)
            g_fin, _, _ = nearest_lines(a_fin, freqs)
            toward = np.full(len(freqs), np.nan)
            if trainable and pat_start is not None:
                _, _, nu0 = nearest_lines(a_start, freqs)
                vel = pat_start @ (-res["g0"][r].ravel())
                toward = np.where(np.abs(nu0 - freqs) > 1e-6, (vel * (np.asarray(freqs) - nu0) > 0).astype(float), np.nan)
            run_rows.append(dict(exp=exp, chunk=chunk, arm=arm, enc=enc, n=n, L=L, E=E, target=r, T=len(freqs),
                                 r2=r2(Y[r, te], F[r, te]), r2_train=r2(Y[r], F[r]),
                                 rec_mean=float(np.mean(rec)), rec_min=float(np.min(rec)),
                                 junk_frac=_junk(Ff[r], XF, freqs),
                                 placed_frac=float(np.mean(g_fin < 0.1)) if not np.isnan(g_fin).any() else np.nan,
                                 toward_frac=float(np.nanmean(toward)) if np.isfinite(toward).any() else np.nan,
                                 alpha_move=float(np.max(np.abs(a_fin - a_start))),
                                 final_loss=float(res["loss_snaps"][r, -1]), **meta))
            if noise_sd > 0:
                run_rows[-1]["r2_clean"] = r2(Yc[r, te], F[r, te])
            if ls:
                tr = splits[r][0]
                yc = Yc[r] if noise_sd > 0 else None
                for tag, a in (("start", a_start), ("final", a_fin)):
                    o = ls_ceiling(a, X, Y[r], tr, te, yc)
                    run_rows[-1].update({f"{k_}_{tag}": v for k_, v in o.items()})
                run_rows[-1]["alpha_start"] = " ".join(f"{v:.6f}" for v in a_start)
                run_rows[-1]["alpha_final"] = " ".join(f"{v:.6f}" for v in a_fin)
            for i, (w, A) in enumerate(zip(freqs, amps)):
                row = dict(exp=exp, chunk=chunk, arm=arm, enc=enc, E=E, target=r, line=i, freq=float(w), amp=float(A),
                           rec=float(rec[i]), gap_start=float(g_start[i]), gap_final=float(g_fin[i]),
                           toward=float(toward[i]), **meta)
                if predictions is not None:
                    row.update({k: float(v[i]) for k, v in predictions[r].items()})
                if snapRec is not None:
                    for s_, v in zip(res["snap_steps"], snapRec[r][:, i]):
                        row[f"rec@{int(s_)}"] = float(v)
                line_rows.append(row)
    pr, pl = _paths(exp, chunk)
    pd.DataFrame(line_rows).to_csv(pl, index=False)
    pd.DataFrame(run_rows).to_csv(pr, index=False)            # written last: marks the chunk as done
    print(f"  [{exp}/{chunk}] {R} targets x {len(arms)} arms in {time.time() - t0:.0f}s")

def _junk(F, X, freqs):
    """Fraction of the model output's variance (on a fine grid) not carried by the target frequencies."""
    B = [np.ones_like(X)] + [f(w * X) for w in freqs for f in (np.cos, np.sin)]
    B = np.stack(B, 1)
    res = F - B @ np.linalg.lstsq(B, F, rcond=None)[0]
    return float(np.sum(res ** 2) / max(np.sum((F - F.mean()) ** 2), 1e-30))

def _phases(rng, T):
    return rng.uniform(0, 2 * np.pi, T)

def random_lines(rng, T, wmax, offset=0.5):
    ints = rng.choice(np.arange(1, wmax + 1), size=T, replace=False)
    return np.sort(ints + rng.uniform(-offset, offset, T))

# =========================================================================== P2-0: static accounting
def redundancy_profile(enc, E):
    """Redundancy R(omega) for omega = 0..reach (float array), via numpy convolution of per-gate combs."""
    a = alpha_for(enc, 1, E, False).ravel().astype(int)
    size = int(np.sum(a)); arr = np.zeros(2 * size + 1); arr[size] = 1.0
    for b in a:
        new = 2 * arr
        new[b:] += arr[:-b] if b > 0 else 0
        new[:-b] += arr[b:] if b > 0 else 0
        arr = new
    return arr[size:]

def p2_0_accounting(encs=("unary", "binary", "ternary", "ternary2", "ternary_rep3"), Es=(4, 6, 8, 14, 40), band=13):
    rows = []
    for enc in encs:
        for E in Es:
            if enc not in ("unary", "ternary_rep3") and E > 14:
                continue
            Rw = redundancy_profile(enc, E)
            rch = reach_of(enc, E)
            inband = Rw[1:band + 1]
            rows.append(dict(encoding=label(enc), E=E, levers=E, reach=rch,
                             lines_in_band=int(np.sum(inband > 0)), theta_params_n2=(E // 2 + 1) * 15,
                             band_R_max_over_min=float(inband.max() / inband[inband > 0].min()) if (inband > 0).any() else np.nan,
                             band_power_share=float(2 * inband.sum() / (Rw[0] + 2 * Rw[1:].sum())),
                             R_low_over_high=float(inband[0] / inband[-1]) if inband[-1] > 0 else np.inf))
    return pd.DataFrame(rows)

# =========================================================================== P2-1: lever geometry
SCEN = {   # anchors (integers on the ternary grid), and how offsets are drawn
    "S1 independent (1,3,9)":            ((1, 3, 9), "random"),
    "S2 shared lever (3,4)":             ((3, 4), "random"),
    "S3 dependent, consistent (1,3,4)":  ((1, 3, 4), "consistent"),
    "S4 dependent, conflicting (1,3,4)": ((1, 3, 4), "conflict"),
    "S5 overdetermined (1,2,3,4)":       ((1, 2, 3, 4), "random"),
    "S6 opposite-sign sharing (2,4)":    ((2, 4), "opposite"),
}

def _offsets(kind, nA, d, rng):
    s = rng.choice([-1, 1], size=nA)
    if kind == "random":
        return s * d
    if kind == "consistent":            # delta_4 = delta_1 + delta_3
        a, b = s[0] * d / 2, s[1] * d / 2
        return np.array([a, b, a + b])
    if kind == "conflict":              # delta_4 = -(delta_1 + delta_3)/... : sign opposite to what levers imply
        a = s[0] * d / 2
        return np.array([a, a, -2 * a])
    if kind == "opposite":              # lines 2 = 3-1 and 4 = 3+1 asked to move apart
        return np.array([-s[0] * d, s[0] * d])
    raise ValueError(kind)

def p2_1_levers(ds=(0.2, 0.4), ratios=(1 / 3, 1.0, 3.0)):
    """Ternary (1,3,9) on 3 qubits (paper circuit). Lines anchored on chosen grid lines and moved off by
    designed offsets; the last anchor's amplitude is scaled by `ratio`. Stores least-squares placement
    predictions (unweighted and power-weighted) for every line."""
    a0 = np.array([1.0, 3.0, 9.0])
    from p2core import _sums
    nu, Tm = _sums(a0)
    for (sname, (anchors, kind)), d, ratio in itertools.product(SCEN.items(), ds, ratios):
        chunk = f"{sname.split()[0]}_d{d}_r{ratio:.2f}"
        if done("p2_1", chunk):
            continue
        rng = np.random.default_rng(_seed(chunk))
        P = np.array([Tm[np.argmin(np.abs(nu - A))] for A in anchors], float)
        tg, preds = [], []
        for _ in range(CFG["NT"]):
            delta = _offsets(kind, len(anchors), d, rng)
            amps = np.ones(len(anchors)); amps[-1] = ratio
            tg.append((np.array(anchors, float) + delta, amps, _phases(rng, len(anchors))))
            preds.append(dict(delta=delta, pred_ls=np.abs(ls_placement(P, delta)),
                              pred_ls_w=np.abs(ls_placement(P, delta, amps ** 2)),
                              rankP=np.full(len(anchors), np.linalg.matrix_rank(P))))
        run_chunk("p2_1", chunk, 3, 1, "ternary", tg, predictions=preds,
                  meta=dict(scenario=sname, d=d, ratio=ratio))

# =========================================================================== P2-2: number of lines
def p2_2_nlines(Ts={3: (1, 2, 3, 4, 6, 8, 10, 13), 4: (1, 2, 4, 6, 8, 12, 16, 24)}):
    """Ternary, paper circuit with k = 3 or 4 qubits; T random off-grid lines (distinct integers + U(-1/2, 1/2)),
    equal amplitudes. Stores the rank of the lever-pattern matrix of the nearest grid lines."""
    from p2core import _sums
    for k, Tlist in Ts.items():
        wmax = (3 ** k - 1) // 2
        nu, Tm = _sums(3.0 ** np.arange(k))
        for T in Tlist:
            chunk = f"k{k}_T{T}"
            if done("p2_2", chunk):
                continue
            rng = np.random.default_rng(7000 + 100 * k + T)
            tg, preds = [], []
            for _ in range(CFG["NT"]):
                w = random_lines(rng, T, wmax)
                tg.append((w, np.ones(T), _phases(rng, T)))
                P = np.array([Tm[np.argmin(np.abs(nu - x))] for x in w], float)
                delta = np.array([x - nu[np.argmin(np.abs(nu - x))] for x in w])
                preds.append(dict(pred_ls=np.abs(ls_placement(P, delta)),
                                  rankP=np.full(T, np.linalg.matrix_rank(P))))
            run_chunk("p2_2", chunk, k, 1, "ternary", tg, predictions=preds, meta=dict(k=k))

def p2_10_complexity(variants=("equal", "random_amp", "noise"), Ts={3: (1, 2, 4, 8, 13), 4: (1, 2, 4, 8, 16, 24)},
                     noise_sd=0.1, amp_range=(0.2, 1.0)):
    """Fit against target complexity (Section 6): m random off-grid lines as in P2-2, on the ternary circuits with
    k = 3 and 4 qubits, with the least-squares ceilings of the starting and final spectrum and the final prefactors.
      equal       equal amplitudes, noise-free (the targets of P2-2 for the same k and m)
      random_amp  amplitudes uniform in amp_range, noise-free
      noise       equal amplitudes, Gaussian noise of standard deviation noise_sd on the scaled target"""
    for var in variants:
        for k, Tlist in Ts.items():
            wmax = (3 ** k - 1) // 2
            nu, Tm = _sums(3.0 ** np.arange(k))
            for T in Tlist:
                chunk = f"{var}_k{k}_T{T}"
                if done("p2_10", chunk):
                    continue
                rng = np.random.default_rng(7000 + 100 * k + T)        # same line positions as P2-2
                arng = np.random.default_rng(_seed("amp" + chunk))
                tg, preds = [], []
                for _ in range(CFG["NT"]):
                    w = random_lines(rng, T, wmax)
                    ph = _phases(rng, T)
                    A = arng.uniform(*amp_range, T) if var == "random_amp" else np.ones(T)
                    tg.append((w, A, ph))
                    P = np.array([Tm[np.argmin(np.abs(nu - x))] for x in w], float)
                    delta = np.array([x - nu[np.argmin(np.abs(nu - x))] for x in w])
                    preds.append(dict(pred_ls=np.abs(ls_placement(P, delta)),
                                      rankP=np.full(T, np.linalg.matrix_rank(P))))
                run_chunk("p2_10", chunk, k, 1, "ternary", tg, predictions=preds, ls=True,
                          noise_sd=noise_sd if var == "noise" else 0.0, meta=dict(k=k, variant=var, m=T))

def p2_11_budget(factors=(3, 10), ms=(4, 8, 24), k=4, nt=8):
    """Optimisation or expressivity? Reruns the first nt equal-amplitude targets of P2-10 (k qubits, m lines) in the
    fixed and warm arms with factor times the joint budget (the warm-up stays at WARM steps), with the least-squares
    references. If the fixed circuit's gap to least squares on its grid closes with more steps, the gap is one of
    optimisation; if it stays, the ansatz or the optimiser cannot reach those coefficients."""
    wmax = (3 ** k - 1) // 2
    for f in factors:
        for T in ms:
            chunk = f"x{f}_k{k}_T{T}"
            if done("p2_11", chunk):
                continue
            rng = np.random.default_rng(7000 + 100 * k + T)            # same targets as P2-2 and P2-10 (equal)
            tg = []
            for _ in range(nt):
                w = random_lines(rng, T, wmax)
                tg.append((w, np.ones(T), _phases(rng, T)))
            run_chunk("p2_11", chunk, k, 1, "ternary", tg, arms=("warm", "fixed"), ls=True,
                      steps=f * CFG["STEPS"], meta=dict(k=k, m=T, factor=f))

# =========================================================================== P2-3: encodings
FAMILIES = {   # name: (T, wmax)
    "F1 low dense (4 lines in 1-5)": (4, 5),
    "F2 mid sparse (3 lines in 1-13)": (3, 13),
    "F3 mid dense (8 lines in 1-13)": (8, 13),
    "F4 wide sparse (3 lines in 1-40)": (3, 40),
    "F5 wide dense (12 lines in 1-40)": (12, 40),
}

def _family_targets(fam, nt):
    T, wmax = FAMILIES[fam]
    rng = np.random.default_rng(_seed(fam))
    return [(random_lines(rng, T, wmax), np.ones(T), _phases(rng, T)) for _ in range(nt)]

def band_block(wmax):
    """Smallest ternary block reaching wmax: (3^b - 1)/2 >= wmax."""
    b = 1
    while (3 ** b - 1) // 2 < wmax:
        b += 1
    return b

def p2_3_encodings(Es=(4, 6, 8, 14), encs=("unary", "binary", "ternary", "ternary2", "ternary_rep"),
                   fams=("F1 low dense (4 lines in 1-5)", "F2 mid sparse (3 lines in 1-13)",
                         "F3 mid dense (8 lines in 1-13)", "F4 wide sparse (3 lines in 1-40)"), snap_every=500):
    """Matched gate count: n = 2 qubits, L = E/2 layers, the same circuit for every encoding;
    only the prefactor initialisation differs. Same targets for every encoding and E (paired).
    'ternary_rep' is resolved per family to the band-sized ternary block repeated over all E gates."""
    for fam in fams:
        tg = _family_targets(fam, CFG["NT"])
        b = band_block(FAMILIES[fam][1])
        for E, enc in itertools.product(Es, encs):
            if enc == "ternary_rep":
                if E < b:
                    continue
                enc = f"ternary_rep{b}"
            chunk = f"{fam.split()[0]}_E{E}_{enc}"
            run_chunk("p2_3", chunk, 2, E // 2, enc, tg, snap_every=snap_every,
                      meta=dict(family=fam, reach=reach_of(enc, E), theta_params=(E // 2 + 1) * 15))

REACH_SETS = {   # ternary_rep: the band-sized block repeated over the same number of gates as unary
    13: {"unary": 14, "binary": 4, "ternary": 4, "ternary2": 6, "ternary_rep3": 14},
    40: {"unary": 40, "binary": 6, "ternary": 4, "ternary2": 8, "ternary_rep4": 40},
}

def p2_3b_matched_reach(sets=REACH_SETS,
                        fams={13: ("F2 mid sparse (3 lines in 1-13)", "F3 mid dense (8 lines in 1-13)"),
                              40: ("F4 wide sparse (3 lines in 1-40)", "F5 wide dense (12 lines in 1-40)")}):
    """Matched reach: each encoding gets the fewest gates (n = 2, even E) that reach the band.
    Unary pays with many gates (and theta parameters); the others with fewer levers. ternary_rep spends the
    same gates as unary on repeated band-sized ternary blocks (same theta count as unary)."""
    for rch, encE in sets.items():
        for fam in fams[rch]:
            tg = _family_targets(fam, CFG["NT"])
            for enc, E in encE.items():
                chunk = f"R{rch}_{fam.split()[0]}_{enc}_E{E}"
                run_chunk("p2_3b", chunk, 2, E // 2, enc, tg,
                          meta=dict(family=fam, reach_set=rch, reach=reach_of(enc, E), theta_params=(E // 2 + 1) * 15))

# =========================================================================== P2-4: bias and learning order
def p2_4_bias(encE=REACH_SETS[13], variants=("on-grid comb", "off-grid comb", "off-grid decaying comb"),
              steps=10000, snap_every=250):
    """Matched reach 13. Target: a line at every integer 1..13 (on-grid), shifted by U(-0.3, 0.3) (off-grid), or
    off-grid with amplitude 1/sqrt(omega) (decaying). Arms: fixed and warm, snapshots every 250 steps to time
    when each line is learned. The redundancy of each target's nearest integer is stored per encoding."""
    for var in variants:
        rng = np.random.default_rng(_seed(var))
        base = np.arange(1, 14, dtype=float)
        tg = []
        for _ in range(CFG["NT"]):
            w = base + (0 if var.startswith("on") else rng.uniform(-0.3, 0.3, 13))
            A = np.ones(13) if "decaying" not in var else 1 / np.sqrt(base)
            tg.append((w, A, _phases(rng, 13)))
        for enc, E in encE.items():
            Rw = redundancy_profile(enc, E)
            preds = [dict(R_eig=np.array([Rw[int(round(x))] for x in t[0]]),
                          R_rel=np.array([Rw[int(round(x))] / Rw[1:14].max() for x in t[0]])) for t in tg]
            chunk = f"{var.split()[0]}_{var.split()[1] if 'decaying' in var else 'eq'}_{enc}_E{E}"
            run_chunk("p2_4", chunk, 2, E // 2, enc, tg, arms=("fixed", "warm"), steps=steps,
                      snap_every=snap_every, predictions=preds, meta=dict(variant=var))

# =========================================================================== P2-5: two targets near one line
def p2_5_pairs(seps=(0.4, 0.6, 0.8, 1.0, 1.2, 1.6), centres=(5.0, 5.5)):
    """Ternary (1,3,9). Two equal lines at c -/+ s/2. Centre 5.0: both nearest the grid line 5 while s < 1;
    centre 5.5: each has its own nearest grid line (5 and 6)."""
    for c, s in itertools.product(centres, seps):
        chunk = f"c{c}_s{s}"
        rng = np.random.default_rng(int(1000 * c + 10 * s))
        tg = [(np.array([c - s / 2, c + s / 2]), np.ones(2), _phases(rng, 2)) for _ in range(CFG["NT"])]
        run_chunk("p2_5", chunk, 3, 1, "ternary", tg, meta=dict(centre=c, sep=s))

# =========================================================================== P2-6: robustness
def p2_6_robustness(fam="F3 mid dense (8 lines in 1-13)", Es=(8, 14), encs=("unary", "binary", "ternary", "ternary2", "ternary_rep3"),
                    settings=(("lr3e-4", 3e-4, None), ("lr3e-3", 3e-3, None), ("steps20k", 1e-3, 20000))):
    """Does the encoding ranking of P2-3 survive other learning rates and 4x longer training?"""
    tg = _family_targets(fam, CFG["NT"])
    for (tag, lr, st), E, enc in itertools.product(settings, Es, encs):
        chunk = f"{tag}_E{E}_{enc}"
        run_chunk("p2_6", chunk, 2, E // 2, enc, tg, arms=("warm", "fixed"), lr=lr, steps=st,
                  meta=dict(family=fam, setting=tag, reach=reach_of(enc, E)))


# =========================================================================== P2-7: grid spacing
def p2_7_spacing(gs=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0), T=3, wlo=1.0, whi=6.0, min_sep=1.2):
    """Ternary (1,3,9) scaled by g on the paper's domain (one step = one unit), paper circuit (3 qubits).
    Lines sit g apart, so the worst start gap is g/2 steps. T target lines drawn uniformly (continuous) in
    [wlo, whi], at least `min_sep` steps apart; the same targets for every g. Prediction (Corollary grid):
    trainable ternary works while g/2 < 1 (best response) and degrades beyond; per line, arrival should depend
    on the start gap in steps, not on g."""
    rng = np.random.default_rng(_seed("p2_7 targets"))
    tg = []
    while len(tg) < CFG["NT"]:
        w = np.sort(rng.uniform(wlo, whi, T))
        if np.min(np.diff(w)) >= min_sep:
            tg.append((w, np.ones(T), _phases(rng, T)))
    for g in gs:
        enc = f"tscaled{g}"
        run_chunk("p2_7", f"g{g}", 3, 1, enc, tg, meta=dict(spacing=g, reach=reach_of(enc, 3)))


# =========================================================================== P2-7b: why lines start the wrong way
def _p27_targets(T=3, wlo=1.0, whi=6.0, min_sep=1.2):
    rng = np.random.default_rng(_seed("p2_7 targets"))          # identical to p2_7_spacing
    tg = []
    while len(tg) < CFG["NT"]:
        w = np.sort(rng.uniform(wlo, whi, T))
        if np.min(np.diff(w)) >= min_sep:
            tg.append((w, np.ones(T), _phases(rng, T)))
    return tg

def p2_7b_forces(gs=(0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0), M=64):
    """Re-creates the start of joint training of P2-7 (same targets, splits, theta seeds, warm-up) and splits the
    prefactor gradient into per-line pulls. With alpha = (g, 3g, 9g) every pattern t gives a distinct line
    nu_m = m g (balanced ternary), so the model is f(x) = sum_m c_m e^{i m g x}, periodic in 2 pi / g; one period
    sampled at M points gives the c_m exactly (DFT). Moving line pair +-m alone changes the loss at rate
        F_m = mean_x 2 (f - y) * 2 Re(i x c_m e^{i m g x})        (training points, as the gradient g0),
    and the chain rule gives g0_j = sum_{m>0} t_j(m) F_m (checked numerically: column `recon_err`).
    Line i (nearest line of target i, pattern t_i) then moves at  v_i = -(t_i . g0) = own_i + cross_i  with
        own_i = -|t_i|^2 F_{m_i}   (its own pull: what the single-line theory describes)
        cross_i = -sum_{m != m_i} (t_i . t_m) F_m   (pulls of every other line sharing a prefactor),
    and cross_i is further split into the other two target lines and the spectator lines."""
    tg = _p27_targets()
    X = np.linspace(-np.pi, np.pi, CFG["NPTS"])
    ys, _ = zip(*[make_target(X, f, a, p) for f, a, p in tg])
    Y = np.stack(ys); R = len(tg); seeds = list(range(R)); splits = [split(len(X), 100 + i) for i in seeds]
    circ = LayeredCircuit(3, 1); ev = make_eval(circ)
    Tpat = np.array(list(itertools.product([-1, 0, 1], repeat=3)), float)
    mval = (Tpat @ np.array([1.0, 3.0, 9.0])).astype(int)
    pos = {m: Tpat[i] for i, m in enumerate(mval) if m > 0}
    ms = np.array(sorted(pos)); Tp = np.stack([pos[m] for m in ms])           # (13, 3)
    d = os.path.join(RES, "p2_7b"); os.makedirs(d, exist_ok=True)
    for g in gs:
        path = os.path.join(d, f"g{g}.csv")
        if os.path.exists(path):
            continue
        t0 = time.time(); rows = []
        a0 = np.tile((g * 3.0 ** np.arange(3)).reshape(1, 3), (R, 1, 1))
        for arm in ("cold", "warm"):
            res = train_runs(circ, X, Y, splits, a0, seeds, warmup=CFG["WARM"] if arm == "warm" else 0, steps=1)
            th = jnp.asarray(res["th_start"]); al = jnp.asarray(res["alpha_start"])
            xp = 2 * np.pi * np.arange(M) / (g * M)
            Fp = np.asarray(ev(jnp.asarray(xp), al, th))                          # (R, M) one period
            for r in range(R):
                c = np.array([np.mean(Fp[r] * np.exp(-1j * m * g * xp)) for m in ms])   # c_m, m > 0
                tr = splits[r][0]; x = X[tr]; y = Y[r, tr]
                f = np.asarray(ev(jnp.asarray(x), al[r:r + 1], th[r:r + 1]))[0]
                dm = 2 * np.real(1j * x[None, :] * c[:, None] * np.exp(1j * np.outer(ms * g, x)))   # (13, N)
                F = np.mean(2 * (f - y)[None, :] * dm, 1)                                     # (13,)
                g0 = res["g0"][r].ravel()
                recon = Tp.T @ F
                freqs = tg[r][0]
                li = [int(np.argmin(np.abs(ms * g - w))) for w in freqs]          # nearest positive line
                for i, w in enumerate(freqs):
                    if w < g / 2:                     # nearest line is the constant (m = 0): nothing can move it
                        rows.append(dict(spacing=g, arm=arm, target=r, line=i, freq=w, gap_start=w, delta=w, m=0,
                                         at_zero=True))
                        continue
                    ti = Tp[li[i]]; delta = w - ms[li[i]] * g
                    coup = Tp @ ti                                                  # t_i . t_m for every m
                    contrib = -coup * F                                             # velocity contributions
                    own = contrib[li[i]]
                    others = [li[j] for j in range(len(freqs)) if j != i and li[j] != li[i]]
                    cross_tgt = contrib[others].sum() if others else 0.0
                    cross_spec = contrib.sum() - own - cross_tgt
                    v = -(ti @ g0)
                    rows.append(dict(spacing=g, arm=arm, target=r, line=i, freq=w, gap_start=abs(delta) / 1.0,
                                     delta=delta, m=int(ms[li[i]]), weight=float(ti @ ti),
                                     v=v, own=own, cross_targets=cross_tgt, cross_spectators=cross_spec,
                                     shared_line=li[i] in [li[j] for j in range(len(freqs)) if j != i],
                                     amp_line=float(np.abs(c[li[i]])), at_zero=False,
                                     recon_err=float(np.max(np.abs(recon - g0)) / max(np.max(np.abs(g0)), 1e-30))))
        pd.DataFrame(rows).to_csv(path, index=False)
        print(f"  [p2_7b/g{g}] {R} targets x 2 arms in {time.time() - t0:.0f}s")

def load_p27b():
    d = os.path.join(RES, "p2_7b")
    fs = sorted(f for f in os.listdir(d) if f.endswith(".csv")) if os.path.isdir(d) else []
    return pd.concat([pd.read_csv(os.path.join(d, f)) for f in fs], ignore_index=True) if fs else pd.DataFrame()


# =========================================================================== P2-8: grid vs ungridded initialisation
def p28_targets(fam, k=3, NS=5):
    """Targets of P2-8 (also used by P2-9 and the classical baselines): NT base targets, each repeated NS times."""
    band = (3 ** k - 1) // 2
    rng = np.random.default_rng(_seed(f"p2_8 {fam} {k}"))
    base = []
    for _ in range(CFG["NT"]):
        w = np.array([11.0, 11.2, 13.0]) if fam == "omega2" else random_lines(rng, 3, band, 0.5)
        base.append((w, np.ones(3), _phases(rng, 3)))
    return [t for t in base for _ in range(NS)]

def p2_8_init(families=("omega2", "random"), NS=5, k=3, only=None):
    """Does the grid matter for trainable frequencies on the paper's own domain [-pi, pi] (one step = 1)?
    Paper circuit, k qubits, one encoding layer. Initialisations of the k prefactors:
      grid    : ternary (1, 3, ..., 3^(k-1))          -- the paper's Trainable Ternary
      ones    : (1, ..., 1), a common default           -- reach k at the start
      random  : U[1, 9] per run and prefactor          -- the paper's random-initialisation baseline (E5)
      random_band  : U[0.5, 4.5]                       -- confined to the band (no line beyond 13.5), but the
                                                          reach can fall short of the band (e.g. all ~2 -> reach 6)
      random_reach : random proportions (Dirichlet(1)) scaled so the prefactors sum to the band edge
                                                          (reach exactly (3^k-1)/2): band-confined AND full reach
    Arms: cold and warm for every initialisation, fixed for the grid (Fixed Ternary reference).
    Targets (unit amplitudes, random phases), NT per family, each run with NS theta seeds:
      omega2 : {11, 11.2, 13}                                       (the paper's example)
      random : 3 lines, distinct integers in 1..(3^k-1)/2, each displaced U(-1/2, 1/2)  (Appendix-D style)
    Same targets, splits and theta seeds for every initialisation and arm (paired by `target`)."""
    band = (3 ** k - 1) // 2
    for fam in families:
        tg = p28_targets(fam, k, NS)                                   # run r = target r // NS, theta seed r
        R = len(tg)
        rr = np.random.default_rng(_seed(f"p2_8 init {fam} {k}"))
        inits = {
            "grid":   np.tile(3.0 ** np.arange(k), (R, 1)),
            "ones":   np.ones((R, k)),
            "random": rr.uniform(1, 9, (R, k)),
        }
        # band-confined random starts (added after E8; separate generators, so the three above are unchanged)
        r2_ = np.random.default_rng(_seed(f"p2_8 init band {fam} {k}"))
        inits["random_band"] = r2_.uniform(0.5, 4.5, (R, k))                 # U[0.5, 4.5]: every line <= 13.5
        r3_ = np.random.default_rng(_seed(f"p2_8 init reach {fam} {k}"))
        w_ = r3_.dirichlet(np.ones(k), R)                                      # random proportions ...
        inits["random_reach"] = band * w_                                      # ... scaled to reach exactly the band
        inits = {n_: inits[n_] for n_ in (only or inits)}
        for name, a in inits.items():
            arms = ("cold", "warm", "fixed") if name == "grid" else ("cold", "warm")
            run_chunk("p2_8", f"{fam}_k{k}_{name}", k, 1, "ternary", tg, arms=arms, alpha0=a.reshape(R, 1, k),
                      meta=dict(family=fam, k=k, init=name, NS=NS))


# =========================================================================== P2-9: misspecified band (omega_max)
def p2_9_omega_max(NS=5, specs=(4, 13, 40, 121), spread_specs=(1, 4, 13)):
    """The grid needs the band edge omega_max: k = ceil(log3(2 omega_max + 1)) gates, prefactors (1, 3, ..., 3^(k-1)).
    Paper circuit (k qubits, full SU(2^k) blocks), same targets, splits and theta seeds as P2-8 (band 13):
      omega2 / random : specified omega_max in `specs` (k = 2, 3, 4, 5): under-, exact and over-specified band;
      spread {1, 4, 13} : specified omega_max in `spread_specs` (k = 1, 2, 3): one more target line covered per step.
    Arms: fixed, cold, warm. Expectations stated beforehand: (H9a) under-specification fails on every line outside the
    reach; (H9b) over-specification costs little on this circuit -- unlike the small n=2 ansatz of P2-3, where reach
    beyond the band was fatal; if it does not, the encoding recommendation (repeat inside the band, do not extend)
    holds for the paper circuit too."""
    for fam in ("omega2", "random"):
        tg = p28_targets(fam, 3, NS); R = len(tg)
        for om in specs:
            k = int(np.ceil(np.log(2 * om + 1) / np.log(3) - 1e-12))
            a0 = np.tile(3.0 ** np.arange(k), (R, 1)).reshape(R, 1, k)
            run_chunk("p2_9", f"{fam}_spec{om}", k, 1, "ternary", tg, arms=("fixed", "cold", "warm"), alpha0=a0,
                      meta=dict(family=fam, spec=om, k=k, reach=(3 ** k - 1) // 2, NS=NS))
    rng = np.random.default_rng(_seed("p2_9 spread"))
    base = [(np.array([1.0, 4.0, 13.0]), np.ones(3), _phases(rng, 3)) for _ in range(CFG["NT"])]
    tg = [t for t in base for _ in range(NS)]; R = len(tg)
    for om in spread_specs:
        k = int(np.ceil(np.log(2 * om + 1) / np.log(3) - 1e-12))
        a0 = np.tile(3.0 ** np.arange(k), (R, 1)).reshape(R, 1, k)
        run_chunk("p2_9", f"spread_spec{om}", k, 1, "ternary", tg, arms=("fixed", "cold", "warm"), alpha0=a0,
                  meta=dict(family="spread", spec=om, k=k, reach=(3 ** k - 1) // 2, NS=NS))

