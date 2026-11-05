# Amendment 1 to protocol v4

Written 30 Oct 2026, before any run of resamples 5-24.

## Reason
Protocol v4, Section 6, tests the primary hypothesis per selected series with a one-sided sign test over 5 resample
means and Holm correction over the 4 selected series. The smallest attainable unadjusted p is 1/32 = 0.031; after Holm
the smallest attainable adjusted p is 4/32 = 0.125. The registered primary test therefore could not reject at the 5%
level for any outcome. This is a design error, found after the v4 circuit runs were analysed. The v4 runs (resamples 0-4)
are reported in full as a pilot; they are not used in the confirmatory test below.

## Change
Everything in v4 stays as registered (data, holdouts, screen, selection, controls, circuits, arms, training), except:
- Confirmatory data: 20 fresh resamples of 3/4 of the development set, seeds 5-24 (`rdexps_v4.py --amend1`),
  3 ansatz seeds each (seeds 100 r + s, as in v4), minimal configuration only, all seven series (selected, control,
  screen negatives), all three arms. Results in `results_rd_v4a/`.
- Analysis: `analyze_rd_v4.py --amend1` (least-squares references on the same resamples).
- Primary test: unchanged in form (minimal circuit, warm - fixed > 0, one-sided sign test over the 20 resample means,
  Holm over the 4 selected series), computed on resamples 5-24 only. Smallest attainable adjusted p: 4 / 2^20.
- Secondary: as v4, on resamples 5-24, minimal configuration only. The repeated configuration is not rerun; its v4
  results are reported as they are.
- Holdout, screen and selection are NOT changed: other holdout folds would contain development points the screen used to
  select the series.

## Scope of the inference (stated in the paper)
All resamples share the same development set and the same holdout. The test therefore asks whether the gain is robust
to the choice of training subset and to training randomness on this holdout, not whether it holds for new data from the
same series.

## Deviations
(none yet)
