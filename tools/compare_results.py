"""Compare two results trees file by file (e.g. a fresh rerun against the shipped results).

    python tools/compare_results.py results_shipped results            # paths relative to the supplement root or absolute

For every CSV present in both trees, rows are matched on the identifying columns they share (target, arm, seed, ...) and
the largest absolute difference of each numeric column is reported; files whose numbers agree to 1e-9 are listed as
identical. The circuit experiments are deterministic for a given code state, so differences beyond floating-point noise
mean that the two trees come from different code.
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
KEYS = ("exp", "chunk", "series", "config", "variant", "family", "method", "k", "m", "D", "omega", "steps_off", "side",
        "spacing", "scenario", "d", "ratio", "enc", "E", "target", "line", "arm", "seed", "resample", "theta_seed",
        "warmup", "factor", "off", "opt", "lr", "shots", "W", "delta0")


def compare(a, b, tol=1e-9):
    A, B = pd.read_csv(a), pd.read_csv(b)
    keys = [c for c in KEYS if c in A.columns and c in B.columns]
    if keys:
        A = A.drop_duplicates(keys); B = B.drop_duplicates(keys)
        M = A.merge(B, on=keys, suffixes=("_a", "_b"))
    else:
        if len(A) != len(B):
            return f"rows {len(A)} vs {len(B)}, no key columns"
        M = A.add_suffix("_a").join(B.add_suffix("_b"))
    num = [c for c in A.columns if c not in keys and A[c].dtype.kind in "fi" and f"{c}_b" in M.columns]
    diffs = {c: float(np.nanmax(np.abs(M[f"{c}_a"] - M[f"{c}_b"]))) if len(M) else np.nan for c in num}
    worst = {c: v for c, v in diffs.items() if v > tol}
    head = f"rows {len(A)}/{len(B)} matched {len(M)}"
    if not worst:
        return f"identical ({head})"
    top = sorted(worst.items(), key=lambda kv: -kv[1])[:4]
    return f"DIFFERENT ({head}): " + ", ".join(f"{c} {v:.3g}" for c, v in top)


if __name__ == "__main__":
    a, b = (Path(p) if Path(p).is_absolute() else ROOT / p for p in sys.argv[1:3])
    for fa in sorted(a.rglob("*.csv")):
        rel = fa.relative_to(a)
        if "cache" in str(rel) or "_quick" in str(rel):
            continue
        fb = b / rel
        print(f"{str(rel):60s} " + (compare(fa, fb) if fb.exists() else "missing in second tree"))
