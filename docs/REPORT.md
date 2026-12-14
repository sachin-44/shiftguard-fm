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
- **Controller.** A fixed five-rule decision table (rollback, retrain candidate, alert on defect-rate
  change, investigate, continue), a promotion gate (golden-set non-regression, gain on recent
  verified data, cross-validated feedback label-noise check) and a cooldown.
- **MLOps.** DVC pipeline (`prepare → features → train → stream → registry → monitor → report`),
  MLflow tracking for every run and a Model Registry with `champion` and `previous` aliases, Evidently
  drift and performance reports, FastAPI service, Streamlit console, Docker Compose, and GitHub
  Actions running lint, tests, a release gate on a frozen golden set and a Docker smoke test.

## 3. Data and protocol

VisA categories pcb1, cashew and candle (2,804 images, 300 defective). For each of three seeds the
images are split 40/15/15/30 into train, validation, test and stream, stratified by category and
label, with near-identical images kept in one split. The leakage audit found no exact or near
duplicates across splits for any seed. Shifts (dimmer lighting, defocus blur, sensor noise) are
applied after splitting, deterministically per image.

Production is simulated by replaying 24 batches of 25 stream images; the change starts at batch 8.
Half of each batch receives a verified label two batches later; these labels are VisA ground truth
replayed in place of a real QA station. Scoring uses the separate test split under each batch's
conditions and is never visible to any policy. Every policy sees exactly the same stream.

## 4. Results

The numbers in this build come from the **handcrafted backbone** (colour histogram, LBP, HOG),
because the build machine could not download pretrained DINOv2 or ResNet18 weights. The Colab
notebook produces the DINOv2 and ResNet18 features; rerunning `dvc repro` then regenerates every
table below with the foundation-model backbone. Full tables: `docs/RESULTS.md`. Mean ± 95% CI over
3 seeds.

**Offline (E1, E4).** On clean test images: AUROC 0.930 ± 0.049, balanced accuracy 0.852 ± 0.057.
Lighting barely moves it (AUROC 0.921), but defocus blur drops balanced accuracy to 0.547 ± 0.167,
with 90% of good parts rejected. Platt calibration halves the calibration error on clean images
(ECE 0.069 → 0.035) without changing the ranking.

**Production replay (E5–E8).**

| Scenario | Policy | Decision errors | Harmful updates | Blocked | Rollbacks |
|---|---|---|---|---|---|
| blur | static | 358.3 ± 114.8 | 0 | 0 | 0 |
| blur | drift-only retraining | 170.0 ± 52.3 | 0.33 | 0 | 0 |
| blur | ShiftGuard | 224.0 ± 344.5 | 0 | 1.67 | 0 |
| contaminated labels | drift-only retraining | 204.0 ± 84.0 | 1.33 | 0 | 0 |
| contaminated labels | ShiftGuard | 321.7 ± 151.6 | 0 | 3.67 | 0 |
| failed update | drift-only retraining | 172.7 ± 1.4 | 1.00 | 0 | 0 |
| failed update | ShiftGuard | 224.7 ± 77.9 | 0.33 | 0.67 | 0.33 |

Summed over all six scenarios, ShiftGuard made **0.67 harmful updates against 2.67 for drift-only
retraining (75% fewer)**, with no harmful update at all in the contaminated-label scenario. In the
lighting scenario ShiftGuard made one harmful promotion (seed 0), which its watch window rolled
back; in the stable and defect-rate scenarios no policy made a harmful update.

**Model registry replay (failed update, seed 0).** v2 passed the gate and was promoted at batch 13,
but the deployed artifact had a feature-order bug. The watch window caught the regression and
rolled the `champion` alias back to v1 at batch 16, three batches later. A correct v3 was promoted
at batch 17; a later v4 was blocked at batch 23 because it was worse than v3 on recent verified
images.

**Evidently cross-check.** Evidently's drift preset and the controller's drift test agreed on every
evaluation window (agreement 1.00): no drift on clean data, drift on blurred data, and the dimmer
lighting not flagged as dataset drift.

## 5. What the results say

1. The safety machinery works as intended: the gate stops updates trained on bad labels, and the
   watch window plus rollback catches a broken deployment within a few batches.
2. It is a trade-off. With this weak backbone, blurred images are hard to tell apart even after
   retraining, so the gate often finds no clear gain and keeps the old model. ShiftGuard therefore
   leaves more decision errors than retraining unconditionally (1,017 vs 787 summed). The ablation
   without the gate (`sg_no_gate`) recovers most of that accuracy but brings the harmful updates back
   (2.67), which isolates the gate as the source of both effects.
3. Several confidence intervals overlap because there are only three seeds; those differences should
   be read as "no clear difference".

## 6. Limitations and next steps

- Run the Colab notebook and regenerate all tables with DINOv2 features (the main experiment).
- Verified labels are replayed ground truth; the contaminated feed and the faulty deployment are
  injected.
- Stream batches are sampled with replacement from the stream split.
- Extend to more VisA categories and more seeds to tighten the intervals.
