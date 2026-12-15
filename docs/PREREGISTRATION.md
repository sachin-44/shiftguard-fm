# Pre-registration of the confirmatory run

> **Provenance.** This file was committed in `5348459` on 2026-12-14 18:05 UTC (tag `prereg-v1`).
> The thresholds were frozen from the tuning seeds in `8a1e8d6` (18:29 UTC), and the results on
> seeds 300-309 were committed in `72f3ea7` (20:04 UTC, tag `confirmatory-v1`); `git log` shows
> the order. A source zip has no `.git` folder, so check this against the public repository
> (https://github.com/sachin-44/shiftguard-fm). The plan below is unchanged. Changes made after
> two reviews are declared separately, before any new run, in [`AMENDMENT_1.md`](AMENDMENT_1.md)
> (tag `amendment-1`); the results of this plan stay reported next to the amended ones.

Written and committed **before** the confirmatory run, and before any model, policy or
feature extractor was run on the new seeds or the three new shift families below. The git
history shows this file landing before any result file produced from seeds 300 to 309.

## Why a confirmatory run

Two external reviews found that the earlier test evidence is not clean. Test seeds 0 to 2 and
the six main scenarios were seen while the controller was being developed, and rule R2 and
the gate fix were designed after a test scenario showed the problem. Separate threshold
tuning does not repair that. The earlier results stay in the repository's history as
**development results**. Only the run described here is confirmatory.

## What is frozen

- **Controller and gate code**: `src/shiftguard/controller.py`, `simulate.py`, `drift.py`,
  `model.py` as of this commit (rules R1 to R6, the promotion gate, rollback, the label check,
  the deployment recipe). The bug fixes from the two reviews (fair feedback holdout, counted
  verification labels, calibration in every deployed model, image-grouped splits) are in this
  commit. No rule is added, removed or changed after this point.
- **Threshold selection procedure**: the `tune` stage picks `perf_drop`, `gate.min_gain` and
  `gate.max_feedback_noise` from the declared 12-point grid by the declared cost, using only
  tuning seeds 100, 101, 102 and the tuning stream settings. Its choice is written to
  `results/tuning/selected.json` before the confirmatory stages run, and is then used as is.
- **Stream settings, policies, cost weights**: as in `params.yaml` at this commit.

## What is new

- **Seeds 300 to 309** (10 seeds). Each seed re-splits the data and redraws every stream.
  None of them was used before. They are added to the leakage audit.
- **Three new shift families**, never seen by any model, tuning run or design decision.
  Their settings come from the physical story, fixed here, and are not tuned:
  - `camera_shift`: the camera mount is bumped. Each part appears rotated by a random angle in
    [-10, 10] degrees and offset by up to 12 pixels.
  - `jpeg`: heavy JPEG compression (quality 10), as after a firmware or bandwidth change.
  - `lens_dirt`: dust or oil on the lens. The same 8 soft dark spots (radius 6 to 16 pixels,
    70% darkening at the centre) appear on every image.
  Each new family is a scenario of its own: clean until batch 8, shifted from then on, with
  the same stream settings as the existing blur scenario.
- The **confirmatory suite** is the 10 scenarios: the six main scenarios (stable, lighting,
  prevalence, blur, contaminated, failed_update), heavy_blur, and the three new families,
  all on the 10 new seeds.

## Hypotheses and analysis

Unit of analysis: one seed. For each seed and policy, the metric is summed over the 10
scenarios of the confirmatory suite. Comparisons are paired by seed (both policies see exactly
the same images and label coins).

**Primary comparison (one)**

- Metric: harmful updates (promotions that lower the deployed model's balanced accuracy on
  the held-out test split by more than 0.02), summed over the suite.
- Comparison: ShiftGuard minus drift-only retraining.
- Test: exact two-sided paired sign-flip permutation test over the 10 seeds (all 1,024 sign
  patterns), alpha 0.05. Effect size: mean paired difference with a 95% percentile bootstrap
  interval (10,000 resamples, fixed seed).

**Key secondary comparisons (five)**, Holm-corrected as one family at alpha 0.05, same test:

1. Decision errors, ShiftGuard minus static (the frozen DINOv2 champion that never updates).
2. Decision errors, ShiftGuard minus drift-only.
3. Unneeded retrains, ShiftGuard minus drift-only.
4. Total cost (errors + 25 x harmful + 10 x unneeded, the declared tuning cost), ShiftGuard minus static.
5. Total cost, ShiftGuard minus drift-only.

A difference whose corrected p-value is at or above 0.05 is reported as **inconclusive**, not as
a win or a loss, whatever its mean.

**Exploratory (no claims)**: every other policy and ablation, each scenario on its own, the
three new families as a group, the label-rule check (contamination 15% and 50%) on the new
seeds, offline backbone comparisons on the new shifts, and the registry replay. They are
reported with paired intervals and uncorrected p-values, labelled exploratory.

## What the static model means here

The static policy is the main baseline: the same calibrated DINOv2 champion, never retrained.
If ShiftGuard does not beat it, the README and report say so and present the contribution as
safe updating (when retraining should be avoided, and whether the gate prevents harmful
updates), not as general operational superiority.

## Rules for the run

- One run. No re-runs to get a different answer, no changes to seeds, scenarios, metrics or
  tests after seeing results.
- If a bug is found after the run that changes the numbers, both the original and the
  corrected numbers are reported with the reason.
- Everything that comes out is reported, including results that go against ShiftGuard.
