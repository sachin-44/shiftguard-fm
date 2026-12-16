# Amendment 1 to the pre-registration (dated 15 December 2026)

This amendment was written and committed **before** any run on the seeds, categories and data it
names. It was committed as `f8373aa0ce0f4a46f13aa8aeb143e16c70992154` on 2026-12-15 and pushed to
the public repository before any experiment job was started; that commit hash and date are the
record. (Git tags could not be created from the environment used for this work; commit hashes are
immutable pins, and the plan text below is unchanged since that commit.) The original pre-registration
([`PREREGISTRATION.md`](PREREGISTRATION.md), commit `5348459`) and its results on seeds 300–309
stay reported unchanged, side by side with the new results, in `docs/RESULTS.md` and the
technical report. Nothing below is tuned on, or changed after seeing, any confirmatory, LOCO or
external result.

## 1. Why

Two independent reviews of the v1 results (7.5/10 and 8.7/10) found that:

1. the cost ignored the verified labels ShiftGuard buys (4,254 vs 2,990 per seed), and the
   baselines did not get the same label budget;
2. candidates were calibrated and gated on related validation data (the gate was in-sample);
3. baselines were missing (drift + gate, periodic retraining, shadow deployment,
   uncertainty-triggered review), the tuning scenarios had no shift where retraining is needed,
   and the optimum sat on the edge of a 12-point grid;
4. the label-noise check did not fail closed, the stream sampled with replacement, and per-seed
   re-splits make seeds less than independent;
5. the registry demo seed had no promotion or rollback, and the Evidently cross-check agreed with
   the controller by construction;
6. all shifts were synthetic and only one dataset was used;
7. the faulty-deployment scenario passed the gate because the gate tested the in-memory
   candidate, not the packaged artifact (already listed as a next step in the v1 report).

## 2. What changes in the system (code committed with this amendment)

| Change | Where |
|---|---|
| **Declared operational cost** per run: 1 × decision error + 25 × harmful update + 10 × unneeded retrain + **0.1 × verified label + 0.1 × reviewed item**. Used for tuning and reporting. A human check costs a tenth of a wrong automatic decision. Exploratory sensitivity: label and review price 0, 0.05, 0.2. | `params.yaml: costs`, `simulate.operational_cost` |
| **Validation split in two halves** per seed (grouped by near-duplicate group, stratified): `val_cal` (Platt scaling, threshold, review band; also used to calibrate candidates together with a share of recent verified feedback) and `val_gate` (the golden set; never used to fit, calibrate or threshold any model). Baseline signals of each model come from the golden half. | `simulate._split_val`, `model.build_deployable` |
| **Label-noise check fails closed**: when too few distinct images exist to estimate it, the estimate is NaN and counts as too high. | `controller.feedback_noise`, `noise_too_high`, `gate` |
| **Stream sampling without replacement** until a pool is used up; reuse is reported as `distinct_image_share`. | `simulate._Cycler` |
| **Packaged-artifact parity check** in the gate: before promotion the artifact that serving will run is scored on the golden images and must agree with the tested candidate on at least 99% of accept/reject decisions. Applies to every gated policy. New ablation `sg_no_artifact_check`. | `controller.artifact_parity` |
| **Label-budget-aware rule (`sg_budget`)**: ShiftGuard whose INVESTIGATE step is taken only if the label-free expected-error increase of the champion on the recent window (mean of min(p, 1−p) against its golden-set baseline), valued over a 200-item payback horizon at the error price, is at least the price of the extra labels it would buy (2 batches × 25 × (1 − label rate) × 0.1). Otherwise it continues (rule R5b). | `simulate.run_policy`, `params.yaml: budget_rule` |
| **New baselines**: `drift_gate` (retrain on drift, through the gate), `periodic` (retrain every K batches through the gate; K tuned from {4, 6, 8, 12} on the tuning seeds with the same cost), `shadow` (on drift, run the candidate artifact in shadow for 4 batches; promote only if it passes the gate on the verified labels of the shadow period; give up after 4 + delay + 4 batches), `unc_review` (never retrains; while drift or uncertainty is flagged, widen the review band to twice the base review rate). | `simulate.run_policy`, `params.yaml: baselines` |
| **Label-budget-matched baselines** `drift_only_m`, `drift_gate_m`, `periodic_m`, `shadow_m`: the verified-label rate is raised to ShiftGuard's own label count on the same seed and scenario divided by 600 (capped at 1). | `simulate.run_seed` |
| **Tuning**: the tuning scenarios add `noise` (sensor noise; never in a test suite), a shift where retraining matters. The grid is widened to `perf_drop` {0.04, 0.08, 0.12, 0.16, 0.20} × `max_feedback_noise` {0.10, 0.15, 0.20, 0.25, 0.30} × `min_gain` {−0.02, 0, 0.02, 0.04} (100 settings). Declared rule: if the optimum sits on an edge of the grid, that parameter is extended one step in that direction **once**, and this is reported. Same tuning seeds (100–102) and tuning stream as v1. | `tune.py`, `params.yaml: tuning` |

The controller rules R1–R6, the head recipe, the drift test, the stream design, the scenarios and
the six original ablations are otherwise unchanged.

**Development checks done before this amendment (honest history).** The new code was smoke-tested
on tuning seeds 100 and 101 only (scenarios `failed_update` and `lighting`); the packaged-artifact
check was added after seeing, on tuning seed 100, that ShiftGuard promoted the faulty artifact
there (the v1 report had already named this as a next step). The MVTec AD 2 world was built once
on development seed 900 to check that it runs; only split sizes, image reuse and the starting
model's accuracy were looked at (balanced accuracy about 0.58 under both regular and other
lighting, i.e. a weak starting model). No policy outcome on seed 900 was looked at. No
confirmatory, LOCO or external seed has been run.

## 3. Confirmatory test (VisA, fresh seeds)

- **Seeds 400–409**, never used before. Splits for these seeds were generated after this
  amendment's code; the v1 seed columns are unchanged.
- Thresholds and K frozen by the `tune` stage (tuning seeds only), committed (hash recorded in
  `docs/RESULTS.md`) before the confirmatory run.
- Suite: the same ten scenarios as v1 (stable, lighting, prevalence, blur, contaminated,
  failed_update, heavy_blur, camera_shift, jpeg, lens_dirt). Per seed each metric is summed over
  the suite; policies are compared per seed on identical streams.
- Test: exact two-sided sign-flip permutation over the ten seeds; interval: 95% percentile
  bootstrap of the mean paired difference (as in v1). A corrected p of 0.05 or more is reported as
  inconclusive whatever the mean.

**Primary** (α = 0.05, one test; the v1 primary re-tested under the amended system):
harmful updates, `shiftguard` − `drift_only`.

**Key secondaries** (one Holm family of nine):

| # | Metric | Comparison |
|---|---|---|
| S1 | operational cost | `shiftguard` − `static` |
| S2 | operational cost | `shiftguard` − `drift_gate_m` |
| S3 | operational cost | `shiftguard` − `periodic_m` |
| S4 | operational cost | `shiftguard` − `shadow_m` |
| S5 | operational cost | `shiftguard` − `unc_review` |
| S6 | operational cost | `sg_budget` − `shiftguard` |
| S7 | operational cost | `sg_budget` − `static` |
| S8 | decision errors | `shiftguard` − `static` |
| S9 | harmful updates | `shiftguard` − `drift_gate_m` |

Everything else is exploratory, including every per-scenario comparison, the ablations, the
cost-sensitivity analysis and the unmatched baselines.

## 4. Pareto view (declared, descriptive)

For each policy, the mean over seeds 400–409 of the per-seed suite totals of (decision errors,
harmful updates, verified labels). A policy is on the front if no other policy is at least as good
on all three and strictly better on one. Reported as a table and figure; no test.

## 5. Leave-one-category-out (LOCO)

For each of the six VisA categories: re-run the whole tuning procedure of section 2 (same grid,
edge rule, cost, tuning seeds 100–102 and tuning stream) on a world **without** that category;
freeze; then run `static`, `drift_only`, `drift_gate`, `shiftguard` and `sg_budget` on a world that
contains **only** that category, on seeds 400–409 and the ten-scenario suite. Unit of analysis =
category (n = 6): per category, the mean over seeds of the per-seed suite totals. Exact two-sided
sign-flip test over the six categories (smallest possible p = 0.03125), bootstrap interval. One
Holm family of three:

| # | Metric | Comparison |
|---|---|---|
| L1 | harmful updates | `shiftguard` − `drift_only` |
| L2 | operational cost | `shiftguard` − `static` |
| L3 | operational cost | `sg_budget` − `static` |

With n = 6 and Holm over three, a comparison can be confirmed only if all six categories point the
same way. A single category's world is small (about 235 stream images), so images are reused;
`distinct_image_share` is reported.

## 6. External evaluation on real lighting changes (MVTec AD 2)

- **Data**: MVTec AD 2 (Heckler-Kram et al., IJCV 2026; CC BY-NC-SA 4.0, used here for a
  non-commercial course project), all eight categories, labelled `test_public` images plus the
  defect-free `train` and `validation` images. Each test scene is the same physical object
  photographed under the dataset's own lighting conditions (regular, overexposed, underexposed and
  the other lighting set-ups named `shift_k`). DINOv2-S/14 features were extracted once by the
  `mvtec2-features` workflow (run 49560810109, commit `bc8e386`) and published as release
  `mvtec2-features-v1`; files are pinned by SHA-256 in `params.yaml`.
- **World**: scenes split 40/15/15/30 per seed, stratified by category and label, every scene kept
  whole. The champion, its calibration half, its golden half and the drift reference use
  **regular** lighting only. The stream draws regular photographs before batch 8 and other-lighting
  photographs after it. The oracle scores on test-split photographs under the same lighting.
- **Scenarios**: `ext_stable`, `real_lighting`, `real_lighting_contaminated` (35% flipped
  verified labels after the change), `real_lighting_failed_update` (first promoted artifact faulty).
- **Frozen**: the thresholds and K from the main VisA tuning; no tuning on MVTec AD 2.
- **Seeds 500–509.** Policies: all baselines, `shiftguard` and `sg_budget`.
- Per seed each metric is summed over the four scenarios. One Holm family of three, same
  comparisons as LOCO (E1 harmful updates `shiftguard` − `drift_only`; E2 operational cost
  `shiftguard` − `static`; E3 operational cost `sg_budget` − `static`), unit = seed.
- **Known limits, stated before the run**: labelled defects exist only in `test_public` (about 120
  defective scenes over eight categories), so the starting model is weak and stream images are
  reused heavily (`distinct_image_share` reported); seeds share the same scenes.

## 7. Other declared analyses

- **Registry demo**: the MLflow registry replay uses the first seed in 400–409 (in order) on which
  `shiftguard` in `failed_update` both promotes and rolls back, read from the confirmatory
  `stream_runs.csv`. If no seed has both, the first seed with a promotion is used, and this is said.
- **Independent drift check**: besides the KS share rule (and Evidently, now labelled a
  consistency check), a domain classifier (logistic regression, 5-fold cross-validated AUC) on the
  full 768-d embeddings separates the reference (train split) from each window; AUC ≥ 0.65 counts
  as drift. Agreement with the KS rule is reported per condition; no claim rests on it.
- **Resplit dependence**: seeds re-split the same 4,709 images, so seeds are not independent
  samples of the population; the LOCO analysis (category as the unit) and the external dataset are
  the two checks that do not share this dependence. Stated as a limitation either way.

## 8. What stays a limitation

There is no real chronological production stream: verified labels are replayed ground truth, the
contaminated feed and the faulty deployment are injected, and VisA shifts are synthetic. MVTec AD 2
supplies real lighting changes of real photographs, but not a time-ordered stream.

## 9. Provenance (commit hashes are the pins)

- v1 pre-registration: commit `5348459` (2026-12-14 18:05 UTC).
- v1 thresholds frozen: commit `8a1e8d6` (18:29 UTC); v1 confirmatory results: commit `72f3ea7`
  (20:04 UTC).
- This amendment: commit `f8373aa` (2026-12-15).
- Amended thresholds and amended results: the commits that add them are recorded in
  `docs/RESULTS.md`, each with the GitHub Actions run that produced it.

## 10. Erratum (added 16 December 2026; the plan text above is unchanged)

Section 2 says the investigation window of `sg_budget` is "2 batches". The code committed in the
same commit `f8373aa`, before any Amendment 1 run, set `budget_rule.investigate_batches: 3` and
used it for **every** table policy, so from Amendment 1 on an investigation (rule R5) labels every
image of the next **three** batches (v1 used two). All Amendment 1 results were produced by that
committed code; the text was wrong, not the runs. Found while preparing Amendment 2 and reported
here rather than corrected silently.
