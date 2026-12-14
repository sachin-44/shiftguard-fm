# ShiftGuard-FM

**Drift-aware MLOps for foundation-model visual inspection.** A frozen foundation-model backbone
(DINOv2-S/14) turns each product image into an embedding; a small scikit-learn head decides
*accept*, *reject* or *send to human review*. Around it sits a full MLOps loop (DVC, MLflow,
Evidently, FastAPI, Streamlit, Docker, GitHub Actions) and a **controller** that answers the
question most drift monitors skip:

> The inputs changed. Should we retrain, alert, look closer, roll back, or do nothing?

Retraining on every drift alarm wastes effort when the change is harmless (a dimmer lamp) and can
make things worse when the new labels are bad or the new model ships broken. ShiftGuard-FM uses a
fixed, readable decision table, a promotion gate and automatic rollback, and is evaluated against
"retrain whenever drift is detected" and against never updating, on six replayed production
scenarios. Its thresholds are tuned on separate tuning scenarios and seeds, then frozen.

## Contents

- [Architecture](#architecture)
- [Tools and what each one does here](#tools-and-what-each-one-does-here)
- [Data and splits](#data-and-splits)
- [The controller](#the-controller)
- [Experiments](#experiments)
- [Headline results](#headline-results)
- [Reproduce](#reproduce)
- [Serving and console](#serving-and-console)
- [Honest limitations](#honest-limitations)
- [Repository layout](#repository-layout)

## Architecture

```mermaid
flowchart LR
  A[VisA images<br/>pcb1, cashew, candle] -->|DVC: prepare| B[Manifest, group-aware splits,<br/>leakage audit]
  B -->|DVC: features| C[Frozen backbone<br/>DINOv2-S / ResNet18 / handcrafted]
  C -->|DVC: train| D[sklearn head<br/>scaler, PCA, logistic regression<br/>+ Platt calibration + review band]
  D -->|MLflow registry<br/>alias: champion| E[FastAPI service]
  E --> F[Streamlit console]
  C -->|stream replay| G[Signals: K-S drift, review rate,<br/>verified accuracy, defect rate]
  G --> H{ShiftGuard<br/>decision table}
  H -->|retrain| I[Candidate model] --> J{Promotion gate}
  J -->|pass| K[Promote: alias champion,<br/>keep alias previous]
  J -->|fail| L[Block, keep champion]
  K --> M{Watch window}
  M -->|worse than previous| N[Rollback to previous]
  G -.->|cross-check| O[Evidently reports]
  P[GitHub Actions] -->|lint, tests, release gate, Docker smoke test| E
```

## Tools and what each one does here

| Tool | Role in this project |
|---|---|
| Python + scikit-learn | Classifier head (StandardScaler, PCA, LogisticRegression), Platt calibration, metrics |
| PyTorch + DINOv2 | Frozen foundation-model feature extractor (DINOv2-S/14, CLS + mean patch token, 768-d) |
| Google Colab | GPU path for the DINOv2 / ResNet18 feature extraction (`notebooks/colab_extract_features.ipynb`, runs the same commands as the GitHub workflow). The published features came from the GitHub Actions workflow, not from Colab (see limitations) |
| DVC | Reproducible pipeline `prepare → features → train → tune → stream → registry → monitor → report` (`dvc.yaml`, `params.yaml`) |
| MLflow | Experiment tracking for every offline run and every stream replay; Model Registry with `champion` and `previous` aliases, promotion and rollback |
| Evidently AI | Data-drift and classification-performance reports; independent cross-check of the controller's drift test |
| FastAPI | `/predict` (image), `/predict/features`, `/monitor/drift`, `/controller/decide`, `/model`, `/health` |
| Streamlit | Console: inspect an image, replay a scenario, see registry history and Evidently reports |
| Docker / Compose | API and console images; optional MLflow tracking server |
| GitHub Actions | CI: Ruff lint, pytest, a model release gate on a frozen golden set, Docker build and smoke test. Also the `extract-features` workflow (DINOv2 / ResNet18 embeddings) and the `benchmark` workflow (latency with pretrained DINOv2) |

## Data and splits

- **Dataset:** [VisA](https://github.com/amazon-science/spot-diff) (Visual Anomaly), categories
  `pcb1`, `cashew`, `candle`: 2,804 images, 300 of them defective. Downloaded from the public AWS
  bucket by `python -m shiftguard.data`.
- **Splits per seed:** five test seeds (0–4) and three separate tuning seeds (100–102). Train 40%, validation 15%, test 15%, stream 30%, stratified by
  category × label. Near-identical images (32×32 grey mean absolute difference < 2) are grouped and
  always land in the same split.
- **Leakage audit** (`results/leakage_audit.json`): zero exact and zero near-duplicate pairs cross
  splits for all eight seeds.
- **Shifts are applied after splitting** and are deterministic per image and seed:
  `lighting` (dimmer lamp, harmless), `blur` (camera defocus, harmful), `noise`, `lighting_blur`.
- **Verified labels.** Production feedback is simulated by replaying VisA ground truth for a share of
  each batch, with a two-batch delay. The `contaminated` scenario flips 35% of those labels to mimic a
  faulty QA feed. This is a stand-in for a real downstream inspection station, and is said plainly
  wherever results are reported.

## The controller

Signals are computed every batch from what a production system can actually see: its own
predictions, the input embeddings, and delayed verified labels.

| Rule | Condition (checked top to bottom, first match wins) | Action |
|---|---|---|
| R1 | During the watch window after a promotion, the new champion is worse than the previous one on the same verified images | **Rollback** |
| R2 | Verified accuracy looks degraded (as in R3) **and** the recent verified labels look unreliable (cross-validated label-noise estimate above the gate's limit) | **Alert on labels**: check the QA feed; do not retrain on it |
| R3 | Verified balanced accuracy dropped below the validation baseline (point estimate down by more than `perf_drop` and the 80% Wilson upper bound below baseline; at least 30 labels and 6 defects; not in cooldown) | **Retrain candidate** |
| R4 | Verified defect rate moved by 2× or more from training, accuracy stable | **Alert production** (label shift; retraining would not help) |
| R5 | Input drift (K-S on 20 embedding PCA components over a 4-batch window, Evidently's rule: p < 0.05 on ≥ 50% of columns), the review rate doubled, or degradation during cooldown | **Investigate**: keep the model, verify more labels for two batches |
| R6 | Otherwise | Continue |

**Promotion gate** (a candidate must pass all three):
1. no regression on the frozen golden set (clean validation images) beyond 0.03 balanced accuracy;
2. at least `min_gain` balanced accuracy over the champion on held-out recent verified images (≥ 4 defects);
3. feedback label-noise estimate ≤ `max_feedback_noise` (3-fold cross-validated disagreement between
   the recent feedback labels and heads trained on trusted data plus the other feedback folds).

**How the thresholds were chosen.** `perf_drop`, `min_gain` and `max_feedback_noise` are picked by
the `tune` stage on tuning seeds 100–102 with a differently configured stream (change at batch 6
instead of 8, 25% instead of 35% flipped labels, defect rate rising to 25% instead of 35%), using
a cost fixed in `params.yaml` before tuning: decision errors + 25 × harmful updates + 10 × unneeded
retrains. 12 settings were tried; the cheapest (`perf_drop` 0.12, `min_gain` 0.02,
`max_feedback_noise` 0.15) is written to `results/tuning/selected.json` and frozen. Only then are
all policies run on the five test seeds. The remaining settings (drift test, window sizes, Wilson
confidence, cooldown, watch window) are fixed defaults, two of them Evidently's own.

Promotions and rollbacks are mirrored into the MLflow Model Registry (`champion`, `previous`).
Balanced accuracy is used instead of F1 because it does not move when the defect rate moves.

## Experiments

| ID | What | Where |
|---|---|---|
| E1 | Handcrafted features (colour histogram, LBP, HOG) + head | `train` stage |
| E2 | Frozen ResNet18 (ImageNet) + head | `train` stage, needs extracted features |
| E3 | Frozen DINOv2-S/14 + head | `train` stage, needs extracted features |
| E4 | E1–E3 + Platt calibration and a review band (10% of validation) | `train` stage (`+cal` rows) |
| E5 | Drift-triggered retraining (`drift_only`) vs static model | `stream` stage |
| E6 | ShiftGuard controller | `stream` stage |
| E7 | Ablations: no gate, no rollback, no investigate step, no abstention, naive F1 trigger, no label-quality rule | `stream` stage |
| Tuning | Controller thresholds chosen on separate tuning seeds and scenarios, then frozen | `tune` stage |
| E8 | Failure injection: the first promoted model is deployed with a feature-order packaging bug | `stream` + `registry` stages |

Scenarios (24 batches × 25 parts, change at batch 8): `stable`, `lighting`, `prevalence`
(defects 10% → 35%), `blur`, `contaminated` (blur + 35% flipped feedback), `failed_update`
(blur + faulty deployment). Every policy sees exactly the same stream. All test results use
5 seeds and report mean ± 95% confidence interval.

## Headline results

All numbers are copied from [`docs/RESULTS.md`](docs/RESULTS.md), which the `report` stage generates
from the files in `results/`. Mean ± 95% CI over the 5 test seeds; controller thresholds were frozen
on separate tuning seeds before these runs. The production replay uses the **DINOv2-S/14**
backbone (the strongest available, picked automatically).

**In one sentence:** with DINOv2, never updating the model makes the fewest wrong decisions; when
updates are attempted, ShiftGuard makes far fewer harmful updates and unneeded retrains than
retraining on every drift alarm, at a decision-error count close to the static model.

**Offline (test split, balanced accuracy unless noted)**

| Backbone | Clean (AUROC) | Clean | Dimmer lighting | Defocus blur | Sensor noise |
|---|---|---|---|---|---|
| Handcrafted (E1) | 0.928 ± 0.021 | 0.847 ± 0.023 | 0.849 ± 0.029 | 0.602 ± 0.128 | 0.578 ± 0.129 |
| ResNet18, ImageNet (E2) | 0.953 ± 0.020 | 0.886 ± 0.023 | 0.732 ± 0.019 | 0.559 ± 0.079 | 0.676 ± 0.074 |
| **DINOv2-S/14 (E3)** | **0.966 ± 0.014** | **0.891 ± 0.017** | **0.897 ± 0.023** | **0.815 ± 0.060** | **0.757 ± 0.116** |

Platt calibration (E4) halves DINOv2's calibration error on clean images (ECE 0.045 → 0.022).

**Production replay with DINOv2 (all six scenarios summed)**

| Policy | Harmful updates | Unneeded retrains | Decision errors |
|---|---|---|---|
| **Static model (never update)** | **0** | **0** | **266.0** |
| Retrain on every drift alarm | 3.40 | 4.20 | 326.8 |
| **ShiftGuard** | **0.80** | **0.60** | 278.8 |
| ShiftGuard without the gate | 1.20 | 1.00 | 284.0 |
| ShiftGuard without rollback | 0.80 | 0.60 | 284.0 |
| ShiftGuard without the label-quality rule | 0.80 | 1.40 | 278.8 |

- **Against drift-triggered retraining:** 76% fewer harmful updates (3.40 → 0.80), 86% fewer
  unneeded retrains (4.20 → 0.60) and 48 fewer wrong decisions.
- **Against the static model:** ShiftGuard is not better on errors. It makes 12.8 more wrong
  decisions over the six scenarios (278.8 vs 266.0) and 0.80 harmful updates that the static model
  avoids by never changing. The static DINOv2 model has the fewest errors.
- **Contaminated feedback (35% wrong labels):** ShiftGuard now matches the static model exactly
  (50.6 errors, 0 harmful updates). Rule R2 sees that the recent labels are unreliable and raises a
  label alert (3.8 per run) instead of retraining. Drift-triggered retraining: 85.8 errors, 1.60
  harmful updates.
- **Faulty deployment:** the faulty model was promoted in 3 of 5 seeds (0.60 per run). Rollback took
  it out of service after 3.0 batches against 4.0 without rollback, and cut errors from 70.0 to 64.8.
  Registry replay, seed 0: promoted at batch 20 with a feature-order bug, `champion` alias rolled
  back to v1 at batch 23.
- **Evidently vs the controller's drift test:** agreed on 100% of evaluation windows.
- **Leakage audit:** 0 exact and 0 near duplicates across splits, all eight seeds.

**Three results that need explaining**

1. *Lighting drifts on the whole stream but no 100-image window is flagged.* Evidently measures
   drift share 0.55 over all 841 stream images, but only 0.17 on average in one 100-image window,
   below the 50% rule, so 0 of 20 windows are flagged (and the controller agrees). The K-S test needs
   more samples to detect a small shift: with 400-image windows, 30% are flagged. The 100-image
   window trades sensitivity for reacting within 4 batches. That is acceptable here because the
   dimmer lighting does not hurt DINOv2 (0.897 balanced accuracy vs 0.891 clean).
2. *Rollback looked useless in the previous version* (334 errors without it vs 339 with it, 3 seeds,
   thresholds tuned on the test scenarios). With frozen thresholds and 5 seeds, rollback now has a
   measured benefit in the one scenario where it can act: 3.0 vs 4.0 batches on the faulty model and
   64.8 vs 70.0 errors. In the other five scenarios rollback never fires and the two policies are
   identical. The intervals overlap, so the error difference is not statistically clear.
3. *ShiftGuard made more errors than drift-only retraining on contaminated feedback in the previous
   version.* The cause was a bug: the gate's label-noise check pooled the last 400 verified labels,
   most of them clean labels from before the change, so the flipped labels were diluted and bad
   candidates passed. The check now uses only the recent window, and rule R2 stops retraining when
   that window is noisy. On the tuning scenarios the bug fix alone removes the harm (the gate
   blocks 4.0 candidates per run); R2 then avoids training those candidates at all. On the test
   seeds, removing R2 leaves errors unchanged but adds 0.80 unneeded retrains in this scenario.

Full tables, ablations, tuning grid and latency are in [`docs/RESULTS.md`](docs/RESULTS.md); the
write-up is [`docs/REPORT.md`](docs/REPORT.md).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

dvc repro            # download VisA (1.9 GB) → splits + audit → features → offline experiments
                     # → controller tuning (tuning seeds) → stream replay (test seeds) → registry → monitoring → tables
pytest -q            # 30 tests: data, shifts, model, controller, drift, simulation, API
make gate            # release gate on the golden set (same check CI runs)
make mlflow          # browse runs and the model registry at http://localhost:5000
make bench           # CPU latency per image
```

**DINOv2 and ResNet18 features.** Two equivalent ways:

1. **GitHub Actions (used for the published results).** Run the `extract-features` workflow
   (CPU, about 50 minutes). It publishes `dinov2_vits14.npz`, `resnet18.npz` and the image manifest
   on the `features` branch.
2. **Google Colab (GPU).** Open `notebooks/colab_extract_features.ipynb`, choose a T4 GPU runtime,
   and add a read-only GitHub token as the Colab secret `GH_TOKEN` (the repository is private). The
   notebook clones the repo, downloads VisA, runs the same two extraction commands (falls back to CPU
   if no GPU is attached), can run `dvc repro` in place, and downloads the two files.

Put both files into `data/features/`. Then `dvc repro` reruns training and everything after it; the
stream stage picks the strongest available backbone automatically (DINOv2 > ResNet18 > handcrafted).

All settings live in `params.yaml`; changing one makes `dvc repro` rerun only the affected stages.

## Serving and console

```bash
make serve           # FastAPI on :8000 (loads models:/shiftguard-head@champion or models/champion.joblib)
make console         # Streamlit console on :8501
docker compose up --build                     # API + console
docker compose --profile tracking up          # plus an MLflow server
```

```bash
curl -F "file=@part.png" localhost:8000/predict
# returns p_defect, decision (normal / defect / review), model_version and latency_ms
```

## Honest limitations

- **The static model has the fewest decision errors.** With a robust backbone, never updating wins
  on raw errors in these scenarios (266.0 vs 278.8 for ShiftGuard). ShiftGuard's value is in making
  updates safe when they are attempted, not in beating a model that never changes.
- **Features came from GitHub Actions, not Colab.** The build machine could not reach the weight
  hosts, so DINOv2 and ResNet18 embeddings were extracted by the `extract-features` workflow on a
  CPU runner (its manifest matched the local one byte for byte). The Colab notebook runs the same
  commands on a GPU; it is provided and checked for syntax, but the published numbers did not come
  from a Colab run.
- **Latency.** Measured on the GitHub Actions runner (2 cores, AMD EPYC) with the pretrained DINOv2
  weights by the `benchmark` workflow: 107 ms per image for DINOv2-S/14 and 0.23 ms for the head and
  decision, batch size 1 (`results/latency_runner.json`). The development-container numbers in
  `results/latency.json` used random weights because the weights could not be downloaded there
  (compute does not depend on the weight values).
- **What was seen during development.** Test seeds 0–2 and the six test scenarios were used while
  building the system (the review found that the first thresholds were tuned on them). The three
  tuned thresholds are now chosen only on the tuning seeds and scenarios, and test seeds 3–4 are
  new. The label-quality rule R2 and the gate fix were designed after seeing the contaminated test
  scenario, then checked on the tuning scenarios. The other settings are fixed defaults.
- **Verified labels are replayed ground truth**, not a live QA station; contamination is simulated.
- **The faulty deployment is injected** (feature-order bug), not observed in the wild.
- **Stream sampling.** Each scenario draws its batches from the stream split with replacement, so
  the same image can appear more than once in a 600-part stream.
- **Three categories, five seeds.** Confidence intervals are still wide (for example 41.0 ± 26.5
  errors on the stable scenario); differences that overlap should be read as "no clear difference".
- **ShiftGuard still makes some mistakes.** It made 0.20 harmful updates per run on the harmless
  lighting change and 0.60 on the faulty deployment (the faulty model passes the gate because the
  gate tests the candidate, not the packaged artifact; rollback then removes it).

## Repository layout

```
params.yaml, dvc.yaml          pipeline definition and every setting
src/shiftguard/
  data.py                      download, manifest, group-aware splits, leakage audit
  shifts.py                    deterministic lighting / blur / noise shifts
  features.py                  handcrafted, ResNet18, DINOv2 feature extraction
  model.py                     sklearn head, calibration, threshold, review band, metrics
  train.py                     E1–E4 offline experiments (MLflow)
  drift.py                     K-S drift monitor on embedding PCA components
  controller.py                decision table, Wilson bounds, promotion gate, label-noise check
  tune.py                      controller threshold tuning on the tuning seeds / scenarios
  simulate.py                  E5–E8 production replay
  registry.py                  MLflow Model Registry: champion / previous aliases, rollback
  monitoring.py                Evidently reports and cross-check
  release_gate.py              CI quality gate
  benchmark.py                 latency
  report.py                    results tables (docs/RESULTS.md)
  api.py                       FastAPI service
app/streamlit_app.py           console
notebooks/                     Colab feature extraction (GPU alternative to the workflow)
.github/workflows/             ci.yml, features.yml (embeddings), benchmark.yml (latency)
tests/                         pytest suite
docs/REPORT.md                 short project report
docs/REGISTRATION.md           title and abstract for registration
```
