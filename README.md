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
"retrain whenever drift is detected" on six replayed production scenarios.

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
| Google Colab | GPU feature extraction for DINOv2 and ResNet18 (`notebooks/colab_extract_features.ipynb`) |
| DVC | Reproducible pipeline `prepare → features → train → stream → registry → monitor → report` (`dvc.yaml`, `params.yaml`) |
| MLflow | Experiment tracking for every offline run and every stream replay; Model Registry with `champion` and `previous` aliases, promotion and rollback |
| Evidently AI | Data-drift and classification-performance reports; independent cross-check of the controller's drift test |
| FastAPI | `/predict` (image), `/predict/features`, `/monitor/drift`, `/controller/decide`, `/model`, `/health` |
| Streamlit | Console: inspect an image, replay a scenario, see registry history and Evidently reports |
| Docker / Compose | API and console images; optional MLflow tracking server |
| GitHub Actions | Ruff lint, pytest, a model release gate on a frozen golden set, Docker build and smoke test |

## Data and splits

- **Dataset:** [VisA](https://github.com/amazon-science/spot-diff) (Visual Anomaly), categories
  `pcb1`, `cashew`, `candle`: 2,804 images, 300 of them defective. Downloaded from the public AWS
  bucket by `python -m shiftguard.data`.
- **Splits per seed (0, 1, 2):** train 40%, validation 15%, test 15%, stream 30%, stratified by
  category × label. Near-identical images (32×32 grey mean absolute difference < 2) are grouped and
  always land in the same split.
- **Leakage audit** (`results/leakage_audit.json`): zero exact and zero near-duplicate pairs cross
  splits for all three seeds.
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
| R2 | Verified balanced accuracy dropped below the validation baseline (point estimate down by > 0.08 and the 80% Wilson upper bound below baseline; at least 30 labels and 6 defects; not in cooldown) | **Retrain candidate** |
| R3 | Verified defect rate moved by 2× or more from training, accuracy stable | **Alert production** (label shift; retraining would not help) |
| R4 | Input drift (K-S on 20 embedding PCA components over a 4-batch window, Evidently's rule: p < 0.05 on ≥ 50% of columns) or the review rate doubled | **Investigate**: keep the model, verify more labels for two batches |
| R5 | Otherwise | Continue |

**Promotion gate** (a candidate must pass all three):
1. no regression on the frozen golden set (clean validation images) beyond 0.03 balanced accuracy;
2. at least +0.02 balanced accuracy over the champion on held-out recent verified images (≥ 4 defects);
3. feedback label-noise estimate ≤ 0.25 (3-fold cross-validated disagreement between the feedback
   labels and models trained on trusted data plus the other feedback folds).

Promotions and rollbacks are mirrored into the MLflow Model Registry (`champion`, `previous`).
Balanced accuracy is used instead of F1 because it does not move when the defect rate moves.

## Experiments

| ID | What | Where |
|---|---|---|
| E1 | Handcrafted features (colour histogram, LBP, HOG) + head | `train` stage |
| E2 | Frozen ResNet18 (ImageNet) + head | `train` stage, needs Colab features |
| E3 | Frozen DINOv2-S/14 + head | `train` stage, needs Colab features |
| E4 | E1–E3 + Platt calibration and a review band (10% of validation) | `train` stage (`+cal` rows) |
| E5 | Drift-triggered retraining (`drift_only`) vs static model | `stream` stage |
| E6 | ShiftGuard controller | `stream` stage |
| E7 | Ablations: no gate, no rollback, no investigate step, no abstention, naive F1 trigger | `stream` stage |
| E8 | Failure injection: the first promoted model is deployed with a feature-order packaging bug | `stream` + `registry` stages |

Scenarios (24 batches × 25 parts, change at batch 8): `stable`, `lighting`, `prevalence`
(defects 10% → 35%), `blur`, `contaminated` (blur + 35% flipped feedback), `failed_update`
(blur + faulty deployment). Every policy sees exactly the same stream. All experiments run on
3 seeds and report mean ± 95% confidence interval.

## Headline results

All numbers are copied from [`docs/RESULTS.md`](docs/RESULTS.md), which the `report` stage generates
from the files in `results/`. Mean ± 95% CI over 3 seeds. The production replay uses the
**DINOv2-S/14** backbone (the strongest available, picked automatically).

**Offline (test split, balanced accuracy unless noted)**

| Backbone | Clean (AUROC) | Clean | Dimmer lighting | Defocus blur | Sensor noise |
|---|---|---|---|---|---|
| Handcrafted (E1) | 0.930 ± 0.049 | 0.852 ± 0.057 | 0.860 ± 0.057 | 0.547 ± 0.167 | 0.525 ± 0.056 |
| ResNet18, ImageNet (E2) | 0.952 ± 0.044 | 0.885 ± 0.055 | 0.729 ± 0.030 | 0.556 ± 0.223 | 0.682 ± 0.200 |
| **DINOv2-S/14 (E3)** | **0.961 ± 0.033** | **0.890 ± 0.045** | **0.899 ± 0.038** | **0.809 ± 0.162** | **0.784 ± 0.189** |

Platt calibration (E4) halves DINOv2's calibration error on clean images (ECE 0.050 → 0.024).

**Production replay with DINOv2 (all six scenarios summed)**

| Policy | Harmful updates | Unneeded retrains | Decision errors |
|---|---|---|---|
| Static model | 0 | 0 | 318 |
| Retrain on every drift alarm | 3.33 | 4.33 | 335 |
| **ShiftGuard** | **1.00** | **2.67** | 339 |
| ShiftGuard without the gate | 3.33 | 2.33 | 352 |

- **Contaminated feedback (35% wrong labels):** harmful updates 1.33 for drift-only retraining,
  0.33 for ShiftGuard (the gate blocked 3.0 candidates per run), 2.33 without the gate.
- **Faulty deployment (registry replay, seed 0):** a candidate was blocked at batch 16 for showing no
  gain; a later one passed the gate and was promoted at batch 20 but shipped with a feature-order
  bug; the watch window rolled the `champion` alias back to v1 at batch 23, three batches later.
- **Evidently vs the controller's drift test:** agreed on 100% of evaluation windows.
- **Leakage audit:** 0 exact and 0 near duplicates across splits, all seeds.

What this shows: the foundation-model backbone itself is the biggest win. DINOv2 keeps 0.81
balanced accuracy under defocus where handcrafted features fall to 0.55, so most shifts do not
need a new model at all, and the static DINOv2 model makes the fewest decision errors. Retraining
on every drift alarm then mostly adds risk (3.33 harmful updates). ShiftGuard cuts harmful updates
by 70% and unneeded retrains by 38% at about the same error count; it is not perfect (1.00 harmful
update vs 0 for never updating). Full tables, ablations and latency are in
[`docs/RESULTS.md`](docs/RESULTS.md); the write-up is [`docs/REPORT.md`](docs/REPORT.md).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt && pip install -e .

dvc repro            # download VisA (1.9 GB) → splits + audit → features → all experiments → tables
pytest -q            # 29+ tests: data, shifts, model, controller, drift, simulation, API
make gate            # release gate on the golden set (same check CI runs)
make mlflow          # browse runs and the model registry at http://localhost:5000
make bench           # CPU latency per image
```

**DINOv2 and ResNet18 features.** Either run the `extract-features` GitHub Actions workflow (CPU,
about 50 minutes; it publishes `dinov2_vits14.npz` and `resnet18.npz` on the `features` branch),
or open `notebooks/colab_extract_features.ipynb` in Google Colab on a GPU. Put both files into
`data/features/`. Then `dvc repro` reruns training and the stream replay; the stream stage picks the
strongest available backbone automatically (DINOv2 > ResNet18 > handcrafted).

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

- **Backbone features were extracted on a GitHub Actions CPU runner** (the build machine could not
  reach the weight hosts); the runner rebuilt the same 2,804 images, and its manifest matched the
  local one byte for byte. DINOv2 latency in `docs/RESULTS.md` was measured locally with the same
  architecture and random weights (compute does not depend on weight values).
- **Verified labels are replayed ground truth**, not a live QA station; contamination is simulated.
- **The faulty deployment is injected** (feature-order bug), not observed in the wild.
- **Stream sampling.** Each scenario draws its batches from the stream split with replacement, so
  the same image can appear more than once in a 600-part stream.
- **Three categories, three seeds.** Confidence intervals are wide; differences that overlap should
  be read as "no clear difference".
- **Never updating is hard to beat with a strong backbone.** On these shifts the static DINOv2 model
  makes the fewest decision errors; the controller's value is in avoiding harmful updates when an
  update is attempted, not in beating a model that never changes.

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
  simulate.py                  E5–E8 production replay
  registry.py                  MLflow Model Registry: champion / previous aliases, rollback
  monitoring.py                Evidently reports and cross-check
  release_gate.py              CI quality gate
  benchmark.py                 latency
  report.py                    results tables (docs/RESULTS.md)
  api.py                       FastAPI service
app/streamlit_app.py           console
notebooks/                     Colab feature extraction
tests/                         pytest suite
docs/REPORT.md                 short project report
docs/REGISTRATION.md           title and abstract for registration
```
