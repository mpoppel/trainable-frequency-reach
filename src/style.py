"""Figure style of the paper (Latin Modern 8 pt, width 6.5 in, Wilson intervals) and plotting helpers.
Use: from style import *"""
from pathlib import Path
import io, numpy as np, pandas as pd, matplotlib as mpl, matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from scipy.optimize import brentq
mpl.rcParams.update({'font.size': 8, 'font.family': 'serif',
                     'font.serif': ['Latin Modern Roman', 'CMU Serif', 'Computer Modern Roman', 'DejaVu Serif'],
                     'mathtext.fontset': 'cm', 'axes.titlesize': 8, 'axes.labelsize': 8, 'legend.fontsize': 7,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'lines.linewidth': 1.0, 'lines.markersize': 3.0,
                     'axes.linewidth': 0.6, 'xtick.major.width': 0.6, 'ytick.major.width': 0.6, 'xtick.major.size': 2.5,
                     'ytick.major.size': 2.5, 'axes.spines.top': False, 'axes.spines.right': False, 'pdf.fonttype': 42,
                     'figure.constrained_layout.use': True})
USETEX = True      # typeset figure text with LaTeX in the paper's fonts (Latin Modern, as tmlr.sty). Needs LaTeX with lmodern.
if USETEX:
    try:
        mpl.rcParams.update({'text.usetex': True, 'text.latex.preamble': r'\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}'})
        _f = plt.figure(figsize=(1, 1)); _f.text(0.5, 0.5, r'Test $R^2\geq0.95$ \texttt{gas}'); _f.savefig(io.BytesIO(), format='pdf'); plt.close(_f)
        print('figure text: LaTeX (lmodern)')
    except Exception as err:
        mpl.rcParams.update({'text.usetex': False}); plt.close('all'); print('figure text: LaTeX not usable, matplotlib fonts |', str(err).splitlines()[0][:90])
TT = (lambda s: r'\texttt{' + s.replace('_', r'\_') + '}') if mpl.rcParams['text.usetex'] else (lambda s: s)
W = 6.5                                            # TMLR text width (inches)
COL = {'fixed': '#7d8c8e', 'cold': '#2471a3', 'warm': '#c0392b', 'classical': '#b7950b'}
MRK = {'fixed': '^', 'cold': 's', 'warm': 'o', 'classical': 'D'}
LST = {'fixed': ':', 'cold': '--', 'warm': '-'}
LAB = {'fixed': 'fixed', 'cold': 'cold', 'warm': 'warm'}
ARMS = ['fixed', 'cold', 'warm']
INK, STEP, U1 = '0.25', '#2471a3', '#b7950b'      # grid lines; one step; first side lobe
UK = np.array([brentq(lambda u: np.tan(u) - u, k * np.pi + 1e-3, k * np.pi + np.pi / 2 - 1e-9) for k in range(1, 10)])
print('stall points u_k/pi (steps):', (UK[:4] / np.pi).round(3))

def wilson(k, n, z=1.96):
    # 95% Wilson interval of a share k/n
    if n == 0: return np.nan, np.nan
    p = k / n; d = 1 + z * z / n; c = (p + z * z / (2 * n)) / d; h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h
def share(s):
    # share of True in a boolean series, with its Wilson interval
    k, n = int(s.sum()), int(s.size); lo, hi = wilson(k, n)
    return pd.Series(dict(rate=k / n if n else np.nan, lo=lo, hi=hi, n=n))
def share_bars(ax, x, g, color, marker, ls='-', mfc=None, label=None, **kw):
    ax.errorbar(x, g.rate, yerr=[np.clip(g.rate - g.lo, 0, None), np.clip(g.hi - g.rate, 0, None)], color=color, marker=marker, ls=ls, mfc=mfc or color,
                capsize=1.5, elinewidth=0.7, capthick=0.7, label=label, **kw)
def iqr_bars(ax, x, v, color, marker, label=None, **kw):
    # median and interquartile range of the values v (one point)
    q = np.quantile(v, [.25, .5, .75])
    ax.errorbar([x], [q[1]], yerr=[[q[1] - q[0]], [q[2] - q[1]]], color=color, marker=marker, capsize=1.5, elinewidth=0.7,
                capthick=0.7, ls='none', label=label, **kw)
def load_dir(d, suffix='.runs.csv'):
    fs = sorted(f for f in Path(d).iterdir() if f.name.endswith(suffix))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
def steps_axes(ax, which='x'):
    # dotted references at one step and at u_1/pi = 1.43 steps
    f = ax.axvline if which == 'x' else ax.axhline
    f(1, color=STEP, lw=0.6, ls=':'); f(UK[0] / np.pi, color=U1, lw=0.6, ls=':')
