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
- **MLOps.** DVC pipeline (`prepare → features → train → tune → stream → registry → monitor → report`),
  MLflow tracking for every run and a Model Registry with `champion` and `previous` aliases, Evidently
  drift and performance reports, FastAPI service, Streamlit console, Docker Compose, and GitHub
  Actions running lint, tests, a release gate on a frozen golden set and a Docker smoke test.

## 3. Data and protocol

VisA categories pcb1, cashew and candle (2,804 images, 300 defective). For each seed the images
are split 40/15/15/30 into train, validation, test and stream, stratified by category and label,
with near-identical images kept in one split. There are five test seeds (0–4) and three tuning
seeds (100–102). The leakage audit found no exact or near duplicates across splits for any of the
eight seeds. Shifts (dimmer lighting, defocus blur, sensor noise) are applied after splitting,
deterministically per image.

Production is simulated by replaying 24 batches of 25 stream images; the change starts at batch 8.
Half of each batch receives a verified label two batches later; these labels are VisA ground truth
replayed in place of a real QA station. Scoring uses the separate test split under each batch's
conditions and is never visible to any policy. Every policy sees exactly the same stream.

**Tuning protocol.** The `tune` stage tries 12 combinations of three controller thresholds on the
tuning seeds with a deliberately different stream (change at batch 6, 25% flipped labels, defect
rate rising to 25%). The cost, fixed before tuning, is decision errors + 25 × harmful updates + 10 ×
unneeded retrains over the six scenarios. The cheapest setting (`perf_drop` 0.12, `min_gain` 0.02,
`max_feedback_noise` 0.15, tuning cost 373.3) is frozen, and only then are all policies run on the
test seeds. No test result influenced the chosen values.

## 4. Results

Full tables: `docs/RESULTS.md` (generated from `results/`). Mean ± 95% CI over 5 test seeds. DINOv2
and ResNet18 features were extracted by the `extract-features` GitHub Actions workflow on CPU from
the same 2,804 images (a Colab notebook offers the same extraction on a GPU).

**Offline (E1–E4), balanced accuracy on the test split.**

| Backbone | Clean | Dimmer lighting | Defocus blur | Sensor noise |
|---|---|---|---|---|
| Handcrafted | 0.847 ± 0.023 | 0.849 ± 0.029 | 0.602 ± 0.128 | 0.578 ± 0.129 |
| ResNet18 (ImageNet) | 0.886 ± 0.023 | 0.732 ± 0.019 | 0.559 ± 0.079 | 0.676 ± 0.074 |
| DINOv2-S/14 | 0.891 ± 0.017 | 0.897 ± 0.023 | 0.815 ± 0.060 | 0.757 ± 0.116 |

DINOv2 has the best clean AUROC (0.966 ± 0.014) and is far more robust: under defocus it keeps 0.815
balanced accuracy, where handcrafted features fall to 0.602 and ResNet18 to 0.559. ResNet18 is also
hurt by the dimmer lighting that DINOv2 ignores. Platt calibration halves DINOv2's calibration error
on clean images (ECE 0.045 → 0.022) without changing the ranking.

**Production replay (E5–E8), DINOv2 backbone, six scenarios summed.**

| Policy | Harmful updates | Unneeded retrains | Decision errors |
|---|---|---|---|
| Static model | 0 | 0 | 266.0 |
| Retrain on every drift alarm | 3.40 | 4.20 | 326.8 |
| ShiftGuard | 0.80 | 0.60 | 278.8 |
| ShiftGuard without the gate | 1.20 | 1.00 | 284.0 |
| ShiftGuard without rollback | 0.80 | 0.60 | 284.0 |
| ShiftGuard without the label rule | 0.80 | 1.40 | 278.8 |

- **Contaminated feedback.** ShiftGuard matches the static model (50.6 errors, no harmful update):
  rule R2 flags the recent labels as unreliable 3.8 times per run and no retrain happens.
  Drift-triggered retraining: 85.8 errors and 1.60 harmful updates.
- **Faulty deployment.** The faulty artifact was promoted in 3 of 5 seeds. Rollback removed it after
  3.0 batches (4.0 without rollback), and errors fell from 70.0 to 64.8.
- **Registry replay (seed 0).** Promoted at batch 20, the deployed artifact carried a feature-order
  bug; the watch window rolled the `champion` alias back to v1 at batch 23.
- **Evidently cross-check.** Evidently and the controller agreed on every evaluation window
  (agreement 1.00).

## 5. What the results say

1. The foundation model is the biggest win. DINOv2's frozen features absorb most of these shifts,
   so **the static DINOv2 model makes the fewest decision errors (266.0)**, and most retraining is
   not needed.
2. Retraining on every drift alarm mostly adds risk: 3.40 harmful updates, 4.20 unneeded retrains
   and 326.8 errors.
3. ShiftGuard's contribution is making updates safe: 76% fewer harmful updates and 86% fewer
   unneeded retrains than drift-only retraining, with 12.8 more errors than the static model
   (278.8 vs 266.0). It is not free of mistakes: 0.80 harmful updates in total, against none for
   never updating.
4. Each component's effect: removing the gate raises harmful updates to 1.20 and errors to 284.0;
   removing rollback keeps the faulty model one batch longer (errors 284.0); removing the label rule
   leaves errors unchanged but adds unneeded retrains (1.40).
5. **Lighting drift without alarms.** On the whole stream Evidently finds drift on 55% of the PCA
   columns, but a 100-image window averages 17%, below the 50% rule, so no window is flagged; with
   400-image windows 30% are flagged. The K-S test needs more samples to see a small shift. Missing
   it costs nothing here, because DINOv2 keeps 0.897 balanced accuracy under that lighting.
6. **Rollback.** In the previous version, removing rollback looked slightly better (334 vs 339
   errors, 3 seeds, thresholds tuned on the test scenarios). With frozen thresholds and 5 seeds,
   rollback helps where it can act (failed deployment: 64.8 vs 70.0 errors, 3.0 vs 4.0 batches on the
   faulty model) and is inactive elsewhere. The intervals overlap.
7. **Contaminated feedback.** The previous version's excess errors here (87.7 vs 62.7 for static)
   came from a bug: the gate's label-noise check pooled mostly clean pre-change labels, diluting
   the flipped ones. Fixing it removes the harm on the tuning scenarios (the gate then blocks 4.0
   candidates per run); R2 avoids training those candidates at all.

## 6. Limitations and next steps

- Verified labels are replayed ground truth; the contaminated feed and the faulty deployment are
  injected.
- Stream batches are sampled with replacement from the stream split.
- Test seeds 0–2 and the test scenarios were seen while the system was built; rule R2 and the gate
  fix were designed after seeing the contaminated test scenario and then checked on the tuning
  scenarios. Test seeds 3–4 and the tuned thresholds are untouched by development.
- DINOv2 latency with pretrained weights, measured on the 2-core GitHub Actions runner, is 107 ms
  per image plus 0.23 ms for the head (`results/latency_runner.json`); the development container could only time the same architecture
  with random weights.
- Extend to more VisA categories and more seeds to tighten the intervals, and give the gate a
  check of the packaged artifact so a faulty build is caught before promotion rather than after.
