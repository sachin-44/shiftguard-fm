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

Full tables: `docs/RESULTS.md` (generated from `results/`). Mean ± 95% CI over 3 seeds. DINOv2 and
ResNet18 features were extracted on a GitHub Actions CPU runner from the same 2,804 images.

**Offline (E1–E4), balanced accuracy on the test split.**

| Backbone | Clean | Dimmer lighting | Defocus blur | Sensor noise |
|---|---|---|---|---|
| Handcrafted | 0.852 ± 0.057 | 0.860 ± 0.057 | 0.547 ± 0.167 | 0.525 ± 0.056 |
| ResNet18 (ImageNet) | 0.885 ± 0.055 | 0.729 ± 0.030 | 0.556 ± 0.223 | 0.682 ± 0.200 |
| DINOv2-S/14 | 0.890 ± 0.045 | 0.899 ± 0.038 | 0.809 ± 0.162 | 0.784 ± 0.189 |

DINOv2 has the best clean AUROC (0.961 ± 0.033) and is far more robust: under defocus it keeps 0.809
balanced accuracy, where handcrafted features and ResNet18 fall close to chance. ResNet18 is also
hurt by the dimmer lighting that DINOv2 ignores. Platt calibration halves DINOv2's calibration error
on clean images (ECE 0.050 → 0.024) without changing the ranking.

**Production replay (E5–E8), DINOv2 backbone, six scenarios summed.**

| Policy | Harmful updates | Unneeded retrains | Decision errors |
|---|---|---|---|
| Static model | 0 | 0 | 318 |
| Retrain on every drift alarm | 3.33 | 4.33 | 335 |
| ShiftGuard | 1.00 | 2.67 | 339 |
| ShiftGuard without the gate | 3.33 | 2.33 | 352 |

With 35% wrong feedback labels, drift-triggered retraining made 1.33 harmful updates per run and
ShiftGuard 0.33, because the gate blocked 3.0 candidates per run; without the gate the figure rose
to 2.33. In the faulty-deployment scenario ShiftGuard served the broken model for 3.0 batches
against 4.0 for drift-only retraining.

**Model registry replay (failed update, seed 0).** A candidate was blocked at batch 16 because it
showed no gain on recent verified images. A later candidate passed the gate and was promoted at
batch 20, but the deployed artifact had a feature-order bug. The watch window caught it and rolled
the `champion` alias back to v1 at batch 23.

**Evidently cross-check.** Evidently's drift preset and the controller's drift test agreed on every
evaluation window (agreement 1.00): drift on blurred data, none on clean data, and the dimmer
lighting not flagged in any window.

## 5. What the results say

1. The foundation model is the biggest win. DINOv2's frozen features absorb most of these shifts,
   so the static DINOv2 model makes the fewest decision errors (318), and most retraining is not
   needed.
2. Because of that, retraining on every drift alarm mostly adds risk: 3.33 harmful updates and 4.33
   unneeded retrains, for no fewer errors.
3. ShiftGuard cuts harmful updates by 70% and unneeded retrains by 38% at about the same error count
   as drift-only retraining. The ablation without the gate brings the harmful updates back (3.33),
   which isolates the gate as the main safety component. ShiftGuard is not perfect: it still made one
   harmful update in total, against none for never updating.
4. With the weaker handcrafted backbone (earlier run, same pipeline) retraining was genuinely needed
   under blur, and the same gate then cost accuracy by blocking useful candidates. How much the
   controller should allow depends on how robust the backbone already is.
5. Many confidence intervals overlap because there are only three seeds; those differences should be
   read as "no clear difference".

## 6. Limitations and next steps

- Verified labels are replayed ground truth; the contaminated feed and the faulty deployment are
  injected.
- Stream batches are sampled with replacement from the stream split.
- The controller thresholds were set during development on the same scenarios; a separate tuning
  set of scenarios would make the comparison stricter.
- Extend to more VisA categories and more seeds to tighten the intervals.
