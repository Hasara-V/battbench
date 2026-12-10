# Prediction intervals: deviation record

`PLAN_v3.md` (commit `6df9915`) fixed the design of `src/conformal.py` before any result.
One event did not follow the plan's "before any result" order exactly. It is recorded
here.

## One-seed dry run before the full run

After the code was written, and before it was committed (`09de955`) and run in full, it
was run once as a test:

- output went to a scratch directory outside the repository, and nothing from it is in
  `results/`;
- seeds = [0] only;
- the networks were capped at 2 training epochs;
- the run was in-process (one worker).

The random forest does not depend on training epochs. So this dry run computed **real
seed-0 RF intervals** (coverage and width) for both datasets, and the real seed-0 RF
EOL ranges. Its +L_mono numbers came from 2-epoch networks and are meaningless.

## Changes after the dry run

No design change was made. The calibration, score, quantile rule, α, models, inner
folds, coverage definitions and EOL-range rule are all exactly as in `PLAN_v3.md`.
The only edits after the dry run, both in the report text of `src/findings.py`, were:

1. "ŷ" in one sentence was replaced with "y_hat", because the character could not be
   printed to the Windows console when output was redirected.
2. The EOL-range table now shows the number of open-ended ranges whenever there is at
   least one. Before, it showed this only when every seed's range was open.

The full run (all 5 seeds, unchanged training settings) produced every number in
section 11 of `results/findings.md`. Its refitted inner +L_mono fits match the cached
inner fits of the original nested selection to within 8.9e-09 Ah RMSE over 340 fits
(`results/conformal_inner_check.csv`).
