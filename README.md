# How Far Can a Trainable Frequency Move? — code, data and Lean proofs

Code, results and Lean 4 formalisation for

> M. Poppel, M. Baumann, S. Wölckert, C. Linnhoff-Popien, J. Stein.
> *How Far Can a Trainable Frequency Move? Resolution, Grids and Coupling in Trainable-Frequency Quantum Models.*

Every table, figure and number of the paper is reproduced by the notebooks from the results in `results/`.

## License

Code (`src/`, `tools/`, `notebooks/`, `lean/`): MIT, see `LICENSE`. Results and figures (`results/`, `figures/`): CC BY 4.0,
see `LICENSE-data`. The real-data series are downloaded from Rdatasets at a pinned commit and are not redistributed here.

## Contents

| Folder | What |
|---|---|
| `lean/` | Lean 4 / Mathlib formalisation of Section 4 in one file, `ResolutionTheory.lean` (122 main theorems, 49 auxiliary lemmas), the axiom check `Axioms.lean`, and the two interval-arithmetic certificates of the computer-assisted step of Proposition 3(a). See `lean/README.md`. |
| `notebooks/` | One notebook per section. Each reproduces the section's tables, figures and numbers from `results/` and reruns an experiment if its results are missing. |
| `src/` | Simulator and experiment modules used by the notebooks. |
| `results/` | Raw results (CSV) behind every number in the paper, and the real-data protocols. |
| `figures/` | Written by the notebooks. |
| `tools/` | `build_notebooks.py` (regenerates the notebooks), `run_notebooks.py` (executes them headless), `compare_results.py` (compares a rerun with the shipped results, file by file). |

## Notebooks

| Notebook | Paper | Experiments (module, results folder) |
|---|---|---|
| `sec4_theory.ipynb` | Section 4, Appendix B, Figures 1 and 2a, Table 3 | closed-form numerics (`realline.py`), interval-arithmetic certificates (`lean/certify_*.py`) |
| `sec5_one_line_to_grid.ipynb` | Section 5, Appendices D and G, Figures 2b, 3, 4 and 6, Tables 4 and 5 | single line (`exps.py`, `single_line/`); barrier crossings (`m6_barrier.py`, `barrier/`); optimiser, targets near zero frequency, shot noise (`extra_exps.py`, `single_line_extra/`); grid spacing (`spacing_v2.py`, `dense_long.py`, `spacing/`); initialisation (`p2exps.p2_8_init`, `init/`); setting following Jaderberg et al. (`m12_jaderberg.py`, `jaderberg/`); misspecified band and classical baselines (`p2exps.p2_9_omega_max`, `classical_baselines.py`, `baselines/`) |
| `sec6_several_lines.ipynb` | Section 6, Appendix E, Figures 5, 7, 8 and 9, Tables 6 to 10 | fit against target complexity and training budget (`p2exps.p2_10_complexity`, `p2exps.p2_11_budget`); designed geometries, number of lines, encodings, robustness (`p2exps.py`, `coupling/`); velocity decomposition (`split_v2.py`, `spacing/split/`); placement references (`placement_ceiling.py`) |
| `sec7_real_data.ipynb` | Section 7, Appendix F, Table 1, Figure 10 | screen (`screen_v4.py`), circuits (`rdexps_v4.py`), analysis as specified in the protocol (`analyze_rd_v4.py`); exploratory training-budget check (`rd_budget.py`, `realdata/results_rd_v4a_budget_x3/`); `realdata/` |

Run a notebook from `notebooks/` (Jupyter) or headless from this folder:

```
pip install -r requirements.txt
python tools/run_notebooks.py                                        # all four notebooks, in order
python tools/run_notebooks.py sec5_one_line_to_grid.ipynb             # or only the ones named
```

Each notebook is saved with its outputs, also if a cell fails; the remaining notebooks still run.

`QUICK = True` in the setup cell runs every experiment with tiny budgets into `*_quick` folders (a smoke test, not the
paper's numbers). `FORCE = True` reruns experiments whose results exist. To rerun one experiment, delete its results
folder. Real data: the screen downloads the Rdatasets series at the pinned commit once (network access needed).

## Results computed by the notebooks

`results/` holds the results of every experiment in the paper, all run on a laptop CPU. This includes the fit-against-complexity experiment
(P2-10, `p2exps.p2_10_complexity`, `coupling/p2_10/`) and the training-budget check (P2-11, `p2exps.p2_11_budget`,
`coupling/p2_11/`). With them in place, the
notebooks reproduce every table, figure and number in minutes; to rerun an experiment from scratch, delete its results
folder. `realdata/screen_rerun/` is a rerun of the screen, which must reproduce the selection
(`results/realdata/selection_v4.json`; the notebook prints the comparison).

The simulations are deterministic: rerunning an experiment with this code reproduces its results to floating-point precision
(checked on an Apple M2 and a Linux x86 machine); in the single-line experiments, an occasional run that ends near a barrier
can end on the other side of it. To check a full rerun, move `results/` aside (keeping `results/realdata/` with the protocol
files), run the notebooks, and compare:

```
python tools/compare_results.py results_shipped results
```

## Compute

All experiments are statevector simulations in JAX (float64) on a CPU. Indicative times on a laptop CPU (Apple M2):
single-line experiments minutes to an hour each; grid spacing and initialisation a few hours; encodings several hours;
real data about a day for pilot and amendment together.

## Real-data protocol

`results/realdata/PROTOCOL_rd_v4.md` (written before the screen or any circuit was run) and
`results/realdata/PROTOCOL_rd_v4_amendment1.md` (written before the confirmatory runs, resamples 5-24).
