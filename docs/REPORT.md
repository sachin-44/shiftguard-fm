# ShiftGuard-FM: short project report

## 1. Problem

A visual inspection model built on frozen foundation-model embeddings is cheap to train, but in
production the camera, the lighting, the defect rate and the label feed all change. A drift
monitor can tell *that* something changed. It cannot tell whether retraining will help. Retraining
on every alarm wastes effort on harmless changes and can ship a worse model when feedback labels
are wrong or the new model is deployed with a bug. ShiftGuard-FM asks: **given the signals a real
plant can see, which action should the MLOps system take?**

## 2. System

- **Model.** Frozen backbone → 768-d embedding (DINOv2-S/14: CLS token + mean patch token) →
  scikit-learn head (StandardScaler, PCA-128, class-balanced logistic regression) → Platt
  calibration → threshold chosen on validation (Youden) → a review band holding the 10% least
  certain validation parts. Output: accept, reject or send to review.
- **Signals.** K-S drift on 20 embedding PCA components (Evidently's rule), review-rate rise,
  balanced accuracy on delayed verified labels with a Wilson bound, verified defect rate, and a
  post-promotion watch comparing the new and previous champion on the same verified images.
- **Controller.** A fixed six-rule decision table (rollback, alert on unreliable labels, retrain
  candidate, alert on defect-rate change, investigate, continue), a promotion gate (golden-set
  non-regression, gain on recent verified data, cross-validated label-noise check on the recent
  feedback) and a cooldown. Three thresholds (`perf_drop`, `min_gain`, `max_feedback_noise`) are
  chosen on a separate tuning set and frozen.
- **MLOps.** DVC pipeline (`prepare → features → train → tune → check → stream → registry → monitor → report`),
  MLflow tracking for every run and a Model Registry with `champion` and `previous` aliases, Evidently
  drift and performance reports, FastAPI service, Streamlit console, Docker Compose, and GitHub
  Actions running lint, tests, a release gate on a frozen golden set and a Docker smoke test.

## 3. Data and protocol

Six VisA categories: pcb1, cashew, candle, chewinggum, fryum and capsules (4,709 images, 600
defective). `pipe_fryum` was in the pre-registered list but failed the leakage audit (384 of its
600 images chain into one near-duplicate group, so it cannot be split without leakage); it was
replaced by `capsules`, which has no near-duplicate pairs, before any model was trained. For each
seed the images are split 40/15/15/30 into train, validation, test and stream, stratified by
category and label, with every near-duplicate group kept whole in one split. There are five test
seeds (0–4), three tuning seeds (100–102) and five check seeds (200–204). The leakage audit found
no exact or near duplicates across splits for any of the 13 seeds. Shifts (dimmer lighting, defocus
blur, sensor noise, and heavy blur) are applied after splitting, deterministically per image.

Production is simulated by replaying 24 batches of 25 stream images; the change starts at batch 8.
Half of each batch receives a verified label two batches later; these labels are VisA ground truth
replayed in place of a real QA station. Scoring uses the separate test split under each batch's
conditions and is never visible to any policy. Every policy sees exactly the same stream.

**Tuning protocol.** The `tune` stage tries 12 combinations of three controller thresholds on the
tuning seeds with a deliberately different stream (change at batch 6, 25% flipped labels, defect
rate rising to 25%). The cost, fixed before tuning, is decision errors + 25 × harmful updates + 10 ×
unneeded retrains over the six main scenarios. The cheapest setting (`perf_drop` 0.12, `min_gain`
0.02, `max_feedback_noise` 0.15, tuning cost 317.0) is frozen, and only then are all policies run
on the test seeds. No test result influenced the chosen values.

**Pre-registered experiments.** Before they were run, one commit fixed: the six categories, a
seventh scenario `heavy_blur` (defocus sigma 2.5 from batch 8, held out of tuning, meant as the case
where retraining should help), and the `check` stage, which tests the label-quality rule on new
seeds 200–204 with 15% and 50% flipped labels. No rule or threshold was changed after these results
were seen.

## 4. Results

Full tables: `docs/RESULTS.md` (generated from `results/`). Mean ± 95% CI over 5 test seeds. DINOv2
and ResNet18 features were extracted by the `extract-features` GitHub Actions workflow on CPU from
the same 4,709 images (a Colab notebook offers the same extraction on a GPU).

**Offline (E1–E4), balanced accuracy on the test split.**

| Backbone | Clean | Dimmer lighting | Defocus blur | Heavy blur | Sensor noise |
|---|---|---|---|---|---|
| Handcrafted | 0.736 ± 0.025 | 0.734 ± 0.022 | 0.553 ± 0.035 | 0.511 ± 0.023 | 0.626 ± 0.048 |
| ResNet18 (ImageNet) | 0.823 ± 0.031 | 0.770 ± 0.038 | 0.623 ± 0.043 | 0.583 ± 0.035 | 0.671 ± 0.021 |
| DINOv2-S/14 | 0.883 ± 0.013 | 0.885 ± 0.023 | 0.828 ± 0.033 | 0.705 ± 0.063 | 0.743 ± 0.033 |

DINOv2 has the best clean AUROC (0.962 ± 0.006, against 0.896 for ResNet18 and 0.818 for
handcrafted features) and is the most robust: under defocus it keeps 0.828 balanced accuracy,
where handcrafted features fall to 0.553 and ResNet18 to 0.623. Heavy blur is the one shift that
hurts DINOv2 clearly (0.705). Platt calibration cuts DINOv2's calibration error on clean images
from ECE 0.062 to 0.023.

**Production replay (E5–E8), DINOv2 backbone, six main scenarios summed.**

| Policy | Harmful updates | Unneeded retrains | Decision errors |
|---|---|---|---|
| Static model | 0 | 0 | 353.4 |
| Retrain on every drift alarm | 4.40 | 4.60 | 471.8 |
| ShiftGuard | 0.40 | 1.40 | 380.2 |
| ShiftGuard without the gate | 0.80 | 1.40 | 401.6 |
| ShiftGuard without rollback | 0.40 | 1.40 | 384.4 |
| ShiftGuard without the investigate step | 0.20 | 0.80 | 364.4 |
| ShiftGuard without the label rule | 0.40 | 2.20 | 380.2 |

**Held-out heavy blur (E9).** Decision errors: static 101.4 ± 64.9, drift-only retraining
67.4 ± 24.5 (1.00 harmful updates per run), ShiftGuard 86.4 ± 41.5 (no harmful update, 1.4
candidates blocked per run). Paired per seed: ShiftGuard minus static −15.0 ± 25.0 (better in 3 of
5 seeds, tied in 2); drift-only minus static −34.0 ± 47.0 (better in 5 of 5); ShiftGuard minus
drift-only +19.0 ± 23.7 (ShiftGuard worse in all 5).

**Fresh label-rule check (E10, seeds 200–204).**

| Flipped labels | Static | Drift-only (harmful) | ShiftGuard (harmful) | Without label rule: unneeded retrains |
|---|---|---|---|---|
| 15% | 51.4 | 71.8 (1.20) | 51.4 (0) | 1.60 |
| 50% | 51.4 | 134.6 (2.80) | 51.4 (0) | 1.60 |

- **Contaminated feedback on the test seeds (35% flipped).** ShiftGuard 71.2 errors, static 54.6,
  drift-only 114.8 (2.40 harmful updates). ShiftGuard matched static in 4 of 5 seeds; in seed 2 one
  candidate passed the gate and was harmful (125 vs 42 errors).
- **Faulty deployment.** The faulty artifact was promoted in 1 of 5 seeds (seed 2). There, rollback
  removed it after 3 batches (4 without rollback) and errors were 117 instead of 138.
- **Registry replay (seed 0).** The gate blocked the only candidate (v2, insufficient gain) at
  batch 20, so v1 stayed champion; no faulty promotion or rollback happens in seed 0.
- **Evidently cross-check.** Evidently and the controller agreed on every evaluation window
  (agreement 1.00).

## 5. What the results say

1. The foundation model is the biggest win. DINOv2's frozen features absorb most of these shifts,
   so **the static DINOv2 model makes the fewest decision errors on the six main scenarios
   (353.4)**, and most retraining is not needed.
2. Retraining on every drift alarm mostly adds risk there: 4.40 harmful updates, 4.60 unneeded
   retrains and 471.8 errors.
3. ShiftGuard makes updates safe: 91% fewer harmful updates and 70% fewer unneeded retrains than
   drift-only retraining, with 26.8 more errors than the static model (380.2 vs 353.4). It is not
   free of mistakes: 0.40 harmful updates in total, against none for never updating.
4. **When retraining is needed, ShiftGuard is too cautious.** On heavy blur it improves on the
   static model on average, but the difference is not significant and drift-only retraining is
   better in every seed. The gate's gain check blocked 7 of 11 candidates because they did not show
   a 0.02 gain on the small recent holdout. The tuning cost weighs a harmful update like 25 wrong
   decisions, which pushes the settings toward caution. Drift-only's extra accuracy came with 1.0
   harmful update per run.
5. **The label-quality rule generalises.** On new seeds and at both a lighter and a heavier
   contamination than any seen before, ShiftGuard matched the static model exactly with no harmful
   update; without the rule the gate still blocked the bad candidates, but 1.6 retrains per run were
   wasted training them.
6. Each component's effect: removing the gate raises harmful updates to 0.80 and errors to 401.6;
   removing rollback keeps the faulty model one batch longer in the one seed where it was promoted
   (384.4 total errors); removing the label rule leaves errors unchanged but adds unneeded retrains
   (2.20). **Removing the investigate step made results better** (364.4 errors, 0.20 harmful
   updates): its extra verified labels made the degradation check fire more often. It is kept
   because changing the design after seeing test results would be tuning on the test set.
7. **Lighting drift without alarms.** On the whole stream Evidently finds drift on 40% of the PCA
   columns, under the 50% rule; a 100-image window averages 8%, so no window is flagged, even at 400
   images. Missing it costs nothing here, because DINOv2 keeps 0.885 balanced accuracy under that
   lighting.

## 6. Limitations and next steps

- Verified labels are replayed ground truth; the contaminated feed and the faulty deployment are
  injected.
- Stream batches are sampled with replacement from the stream split.
- Test seeds 0–2 and the six main test scenarios were seen while the system was built; rule R2 and
  the gate fix were designed after seeing the contaminated test scenario. They were then tested on
  pre-registered new seeds and contamination rates (E10). The heavy-blur scenario and six-category
  data set were fixed before any result existed; `pipe_fryum` was swapped for `capsules` after the
  leakage audit and before any model was trained.
- The gate cannot see a fault in the packaged artifact (it tests the candidate), so the faulty
  deployment is only caught after promotion, by rollback.
- DINOv2 latency with pretrained weights, measured on the 2-core GitHub Actions runner, is 107 ms
  per image plus 0.23 ms for the head (`results/latency_runner.json`); the development container
  could only time the same architecture with random weights.
- Next: a gain check that uses more verified labels (or a lower `min_gain`) under strong shifts,
  tuning scenarios that include a shift where retraining is needed, more seeds to tighten the
  intervals, and a check of the packaged artifact before promotion.
