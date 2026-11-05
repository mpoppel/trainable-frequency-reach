# Real-data protocol v4 (pre-registered 30 Oct 2026, before any v4 screen or circuit run)

Replaces the protocol of `screen_offgrid.py` (v3) for the paper's Section 6. Reason for the change: in v3 the
screen chose the band and decided pass/fail on the held-out points of the same five splits that later scored the
circuits (selection on the evaluation data). v4 separates the two. Everything not listed here is unchanged from v3.

## 1. Data
- Source: Rdatasets, pinned to commit `1dcc2bf5f955cc1224a3e1307256e1fe86b68dae` (master on 30 Oct 2026).
- Candidates, window and preprocessing as in v3: every univariate, regularly sampled series (`rownames,time,value`)
  with at least 120 observations; last min(n, 512) observations; skipped if missing values or constant; affine trend
  removed, centred, scaled to max|y| = 0.8; duplicates removed; inputs x_k = -pi + 2 pi k / n_w.

## 2. Holdout (never seen by the screen)
- Per series, a fixed random 20% of the window is the **holdout**. The permutation is seeded by the first 8 bytes of
  SHA-256 of the series name (`package/item`), so it is reproducible and independent of the screen.
- The other 80% is the **development set**. The screen and all circuit training use only the development set.
  Every number reported in the paper's real-data section is held-out R^2 on the holdout.

## 3. Screen (development set only)
- Inner splits: 5 random 2/3 : 1/3 splits of the development set (seeds 0-4).
- Band W in {13, 40} (capped so that 2W + 1 <= 0.6 n_train, n_train = inner training size): 13 unless 40 improves the
  median inner-test R^2 of the grid fit by at least 0.02.
- Grid fit and moved fit as in v3 (the K in {1,2,3} strongest lines with w >= 2 freed within one step, not below 1.5,
  variable projection). Statistics are medians over the inner splits.
- Pass: R2_grid >= 0.6, gain_3 >= 0.01, the grid fit on the development set stays within [-1, 1], strongest freed
  line not pinned at 1.5. Selection: all passing series, at most four, largest gain_3 first.
- Trend check (reported, not used for selection): gain_3 with only lines w >= 3 freed.

## 4. Controls (fixed by rule before the screen is run)
- Named control: Nottingham (`datasets/nottem`), run whatever its screen result.
- Screen negatives: the two series with the highest R2_grid among those that do not pass, have R2_grid >= 0.6,
  |gain_3| <= 0.003 and an unpinned top line (Nottingham excluded). They test whether the screen's negatives are
  true negatives.

## 5. Circuits
- Unchanged from v3: four qubits, prefactors (1,3,9,27); configurations *minimal* (one encoding layer) and
  *repeated* (two layers); arms fixed / cold / warm; Adam 1e-3, minibatch 40, 7000 steps per arm (warm: 2000 theta-only
  + 5000 joint).
- Training data: 5 resamples, each a random 3/4 of the development set (seeds 0-4), 3 ansatz seeds each (15 runs per
  arm). Evaluation: held-out R^2 on the fixed holdout.

## 6. Analysis
- Independent unit: the resample. Per series and configuration, paired differences (same resample and seed) are
  averaged over the 3 seeds, giving 5 values.
- Primary hypothesis, per selected series: minimal circuit, warm - fixed > 0. Test: one-sided sign test over the
  5 resample means (smallest attainable p = 1/32), with Holm correction over the selected series.
- Secondary: cold - fixed, warm - cold, the repeated configuration, the controls; reported with the same test and
  Holm correction over all secondary comparisons, and as effect sizes with ranges.
- Minimum detectable difference for warm - cold: 80% power, 5% two-sided, from the spread of the 5 resample means.
- Least-squares references (grid and three lines freed) on the same resamples, scored on the holdout.

## 7. Deviations
Any change after this file is dated is listed here with date and reason, and reported in the paper.
