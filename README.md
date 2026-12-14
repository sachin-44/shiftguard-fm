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
scenarios. Its thresholds are tuned on separate tuning scenarios and seeds, then frozen. Two
further experiments were fixed in a commit before they were run: a held-out heavy-blur scenario
where retraining should help, and a fresh test of the label-quality rule on new seeds.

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
  A[VisA images<br/>6 categories] -->|DVC: prepare| B[Manifest, group-aware splits,<br/>leakage audit]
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
| Google Colab | Independent reproduction (`notebooks/colab_reproduction.ipynb`): fetches the released features, checks their checksums, re-extracts DINOv2 on a GPU for a sample of images under every shift and compares, then can rerun the whole pipeline. The published features came from the GitHub Actions workflow (see limitations) |
| DVC | Reproducible pipeline `prepare → fetch_features + features → train → tune → check → stream → registry → monitor → report` (`dvc.yaml`, `params.yaml`); `fetch_features` downloads the DINOv2 / ResNet18 files and checks them against SHA-256 pins |
| MLflow | Experiment tracking for every offline run and every stream replay; Model Registry with `champion` and `previous` aliases, promotion and rollback |
| Evidently AI | Data-drift and classification-performance reports; independent cross-check of the controller's drift test |
| FastAPI | `/predict` (image), `/predict/features`, `/monitor/drift`, `/controller/decide`, `/model`, `/health` |
| Streamlit | Console: inspect an image, replay a scenario, see registry history and Evidently reports |
| Docker / Compose | API and console images; optional MLflow tracking server |
| GitHub Actions | CI: Ruff lint and format check, pytest, a model release gate on the golden set (validation images), Docker build with DINOv2 weights baked in, and a smoke test that sends a real image to `/predict` and checks it against the published features. Also `extract-features` (DINOv2 / ResNet18 embeddings, published as a checksummed release), `benchmark` (latency) and `screenshots` (demo images of the running services) |

## Data and splits

- **Dataset:** [VisA](https://github.com/amazon-science/spot-diff) (Visual Anomaly), categories
  `pcb1`, `cashew`, `candle`, `chewinggum`, `fryum`, `capsules`: 4,709 images, 600 of them
  defective. (`pipe_fryum` was planned but failed the leakage audit before any model was run: 384 of
  its 600 images chain into one near-duplicate group, so it was replaced by `capsules`.) Downloaded from the public AWS
  bucket by `python -m shiftguard.data`.
- **Splits per seed:** ten confirmatory seeds (300–309, fixed in [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md) and never used before) and three separate tuning seeds (100–102). Seeds 0–4 and 200–204 were used during development and no longer produce any reported number. Train 40%, validation 15%, test 15%, stream 30%, stratified by
  category × label. Near-identical images (32×32 grey mean absolute difference < 2) are grouped and
  always land in the same split.
- **Leakage audit** (`results/leakage_audit.json`): zero exact and zero near-duplicate pairs cross
  splits for all 13 seeds (10 confirmatory, 3 tuning).
- **Shifts are applied after splitting** and are deterministic per image and seed:
  `lighting` (dimmer lamp, harmless), `blur` (camera defocus, sigma 1), `heavy_blur` (sigma 2.5), `noise`, `lighting_blur`,
  and three **new families fixed before any model saw them**: `camera_shift` (bumped mount: rotation up
  to 10 degrees, offset up to 12 px), `jpeg` (quality 10 compression) and `lens_dirt` (the same eight
  dark spots on every image).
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
1. no regression on the golden set (the clean validation images of the seed; the same set picks the
   threshold and calibration, and the CI release gate uses it too) beyond 0.03 balanced accuracy;
2. at least `min_gain` balanced accuracy over the champion on held-out recent verified images (≥ 4 defects);
3. feedback label-noise estimate ≤ `max_feedback_noise` (3-fold cross-validated disagreement between
   the recent feedback labels and heads trained on trusted data plus the other feedback folds; folds
   are split by image, so a repeated image never sits on both sides).

The gate's held-out recent images (40% of the recent images, split by image ID) are only held out for
policies that use the gate; retraining without a gate trains on all of its feedback. Every candidate
is built by the same recipe as the first champion: head fitted on the feedback, Platt-calibrated, and
threshold and review band picked on the golden set, never on the training rows.

**How the thresholds were chosen.** `perf_drop`, `min_gain` and `max_feedback_noise` are picked by
the `tune` stage on tuning seeds 100–102 with a differently configured stream (change at batch 6
instead of 8, 25% instead of 35% flipped labels, defect rate rising to 25% instead of 35%), using
a cost fixed in `params.yaml` before tuning: decision errors + 25 × harmful updates + 10 × unneeded
retrains. 12 settings were tried; the cheapest (`perf_drop` 0.12, `min_gain` 0.02,
`max_feedback_noise` 0.15, tuning cost 317.0) is written to `results/tuning/selected.json` and frozen. Only then are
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
| E9 | Pre-registered held-out scenario `heavy_blur` (defocus sigma 2.5), where retraining is expected to help | `stream` stage |
| E10 | Pre-registered fresh test of the label-quality rule: new seeds 200–204, 15% and 50% flipped labels | `check` stage |
| E8 | Failure injection: the first promoted model is deployed with a feature-order packaging bug | `stream` + `registry` stages |

Scenarios (24 batches × 25 parts, change at batch 8): `stable`, `lighting`, `prevalence`
(defects 10% → 35%), `blur`, `contaminated` (blur + 35% flipped feedback), `failed_update`
(blur + faulty deployment), plus the held-out `heavy_blur`. Every policy sees exactly the same stream. All test results use
5 seeds and report mean ± 95% confidence interval.

## Headline results

All numbers are copied from [`docs/RESULTS.md`](docs/RESULTS.md), which the `report` stage generates
from the files in `results/`. Mean ± 95% CI over the 5 test seeds, 6 VisA categories; controller
thresholds were frozen on separate tuning seeds before these runs. The production replay uses the
**DINOv2-S/14** backbone (the strongest available, picked automatically).

**In one sentence:** with DINOv2, never updating the model makes the fewest wrong decisions on the
six main scenarios; when updates are attempted, ShiftGuard makes far fewer harmful updates and
unneeded retrains than retraining on every drift alarm. On the held-out heavy-blur scenario, where
retraining does help, ShiftGuard beats never updating but is too cautious to match plain retraining.

**Offline (test split, balanced accuracy unless noted)**

| Backbone | Clean (AUROC) | Clean | Dimmer lighting | Defocus blur | Heavy blur | Sensor noise |
|---|---|---|---|---|---|---|
| Handcrafted (E1) | 0.818 ± 0.021 | 0.736 ± 0.025 | 0.734 ± 0.022 | 0.553 ± 0.035 | 0.511 ± 0.023 | 0.626 ± 0.048 |
| ResNet18, ImageNet (E2) | 0.896 ± 0.037 | 0.823 ± 0.031 | 0.770 ± 0.038 | 0.623 ± 0.043 | 0.583 ± 0.035 | 0.671 ± 0.021 |
| **DINOv2-S/14 (E3)** | **0.962 ± 0.006** | **0.883 ± 0.013** | **0.885 ± 0.023** | **0.828 ± 0.033** | **0.705 ± 0.063** | **0.743 ± 0.033** |

Platt calibration (E4) cuts DINOv2's calibration error on clean images from 0.062 to 0.023 (ECE).

**Production replay with DINOv2 (six main scenarios summed)**

| Policy | Harmful updates | Unneeded retrains | Decision errors |
|---|---|---|---|
| **Static model (never update)** | **0** | **0** | **353.4** |
| Retrain on every drift alarm | 4.40 | 4.60 | 471.8 |
| **ShiftGuard** | **0.40** | **1.40** | 380.2 |
| ShiftGuard without the gate | 0.80 | 1.40 | 401.6 |
| ShiftGuard without rollback | 0.40 | 1.40 | 384.4 |
| ShiftGuard without the investigate step | 0.20 | 0.80 | 364.4 |
| ShiftGuard without the label-quality rule | 0.40 | 2.20 | 380.2 |

- **Against drift-triggered retraining:** 91% fewer harmful updates (4.40 → 0.40), 70% fewer
  unneeded retrains (4.60 → 1.40) and 91.6 fewer wrong decisions.
- **Against the static model:** ShiftGuard makes 26.8 more wrong decisions (380.2 vs 353.4) and
  0.40 harmful updates that the static model avoids by never changing.
- **Held-out heavy blur (pre-registered, sigma 2.5):** DINOv2 drops to 0.705 balanced accuracy, so
  retraining should help, and it does. Decision errors: static 101.4, ShiftGuard 86.4, retrain on
  every alarm 67.4. Per seed, ShiftGuard beat static by 15.0 ± 25.0 errors (better in 3 of 5
  seeds, tied in 2) and drift-only beat static in 5 of 5. ShiftGuard was worse than drift-only in all 5 seeds
  (+19.0 ± 23.7), because its gate blocked 7 of 11 candidates for not showing a 0.02 gain on the
  small recent holdout. Drift-only paid for its lead with 1.0 harmful update per run; ShiftGuard
  had none.
- **Fresh test of the label-quality rule (pre-registered, new seeds 200–204):** with 15% and with
  50% flipped labels, ShiftGuard matched the static model exactly (51.4 errors) with no harmful
  update. Drift-only retraining: 71.8 and 134.6 errors, 1.2 and 2.8 harmful updates. Without the
  rule, errors were the same but there were 1.6 unneeded retrains per run in both settings.
- **Contaminated feedback on the test seeds (35% flipped):** ShiftGuard 71.2 errors vs 54.6 static
  and 114.8 drift-only. It matched static in 4 of 5 seeds; in seed 2 the label-noise estimate came
  in under the limit, a candidate passed the gate, and it was harmful (125 vs 42 errors).
- **Faulty deployment:** the faulty artifact was promoted in 1 of 5 seeds. There, rollback removed it
  after 3 batches (4 without rollback) and saved 21 errors (117 vs 138).
- **Evidently vs the controller's drift test:** agreed on 100% of evaluation windows.
- **Leakage audit:** 0 exact and 0 near duplicates across splits, all 13 seeds.

**Results that need explaining**

1. *The investigate step did not help in this run.* Without it, ShiftGuard makes fewer errors
   (364.4 vs 380.2) and fewer harmful updates (0.20 vs 0.40). The extra verified labels it requests
   make the degradation check fire more often, which here led to more retrains, not better ones.
   It is kept as designed because removing it after seeing test results would be tuning on the test.
2. *Lighting drift is not flagged.* Over all 1,413 stream images Evidently finds drift on 40% of
   the PCA columns, under the 50% rule, and a 100-image window averages 8%, so no window is flagged
   (even with 400-image windows). This does no harm: DINOv2 keeps 0.885 balanced accuracy under
   that lighting.
3. *Why ShiftGuard is slow on heavy blur.* The tuned settings favour caution (`perf_drop` 0.12,
   `min_gain` 0.02), because the tuning cost weighs a harmful update like 25 wrong decisions and no
   tuning scenario contains a shift this strong. That is the price of the safety measured above.

Full tables, ablations, tuning grid and latency are in [`docs/RESULTS.md`](docs/RESULTS.md); the
write-up is [`docs/REPORT.md`](docs/REPORT.md).

## Reproduce

Python 3.13 on Linux. Every package is pinned: `requirements.lock` is the full environment the
results were produced with, `requirements.txt` the direct dependencies, `requirements-torch.txt`
CPU PyTorch.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock -r requirements-torch.txt && pip install -e . --no-deps

export GITHUB_TOKEN=...   # read access to this private repository (for the feature release)
dvc repro            # download VisA (1.9 GB) → splits + leakage audit → fetch DINOv2/ResNet18 features
                     # (checksummed) + handcrafted features → offline experiments → tuning (tuning seeds)
                     # → label-rule check → confirmatory replay (seeds 300-309) → registry → monitoring → tables
pytest -q            # 40 tests: data, shifts, model, controller, drift, simulation, statistics, registry, API
make lint            # ruff check + ruff format --check (same as CI)
make gate            # release gate on the golden set (same check CI runs)
make mlflow          # browse runs and the model registry at http://localhost:5000
```

**DINOv2 and ResNet18 features.** Embedding 4,709 images under 9 shifts is too slow for a laptop
CPU, so the `extract-features` GitHub Actions workflow does it once (CPU runners, DINOv2 pinned to
one commit of `facebookresearch/dinov2`) and publishes the files twice: as the immutable release
`features-v2` (with `SHA256SUMS` and `provenance.json`: DINOv2 commit, weight checksums, PyTorch
version) and on the `features` branch. The `fetch_features` stage downloads them (release when
`GITHUB_TOKEN` is set, otherwise the branch through git), checks each file against the SHA-256
pinned in `params.yaml`, and checks that they were made from the same image manifest. If anything
is missing or different, the pipeline stops with an error; nothing falls back to another backbone.
`notebooks/colab_reproduction.ipynb` re-extracts a sample on a Colab GPU and compares.

All settings live in `params.yaml`; changing one makes `dvc repro` rerun only the affected stages.

## Serving and console

```bash
make serve           # FastAPI on :8000 (loads models:/shiftguard-head@champion or models/champion.joblib)
make console         # Streamlit console on :8501
docker compose up --build                     # API + console
docker compose --profile tracking up mlflow   # MLflow UI over mlruns.db (run dvc repro first)
```

```bash
curl -F "file=@part.png" localhost:8000/predict
# returns p_defect, decision (normal / defect / review), model_version and latency_ms
```

## Honest limitations

- **The static model has the fewest decision errors on the six main scenarios** (353.4 vs 380.2
  for ShiftGuard). ShiftGuard's value there is in making updates safe when they are attempted. On
  heavy blur, where updating is needed, ShiftGuard beats static but plain retraining beats both.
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
  building the system. The three tuned thresholds are chosen only on the tuning seeds and
  scenarios. The label-quality rule R2 and the gate fix were designed after seeing the contaminated
  test scenario; they were then tested on new seeds and new contamination rates fixed in advance
  (`check` stage). The heavy-blur scenario and the 6-category data set were also fixed in a commit
  before any result existed. One change was made after that commit and before any model was run:
  `pipe_fryum` failed the leakage audit and was replaced by `capsules`.
- **Verified labels are replayed ground truth**, not a live QA station; contamination is simulated.
- **The faulty deployment is injected** (feature-order bug), not observed in the wild.
- **Stream sampling.** Each scenario draws its batches from the stream split with replacement, so
  the same image can appear more than once in a 600-part stream.
- **Six categories, five seeds.** Confidence intervals are still wide; differences that overlap
  should be read as "no clear difference". Paired per-seed differences are given for heavy blur.
- **ShiftGuard still makes mistakes.** One harmful promotion under contaminated feedback (seed 2),
  one faulty deployment that the gate cannot see (it tests the candidate, not the packaged
  artifact; rollback then removes it), and blocked useful candidates under heavy blur.

## Repository layout

```
params.yaml, dvc.yaml          pipeline definition and every setting
src/shiftguard/
  data.py                      download, manifest, group-aware splits, leakage audit
  shifts.py                    deterministic lighting / blur / heavy blur / noise shifts
  features.py                  handcrafted, ResNet18, DINOv2 feature extraction
  model.py                     sklearn head, calibration, threshold, review band, metrics
  train.py                     E1–E4 offline experiments (MLflow)
  drift.py                     K-S drift monitor on embedding PCA components
  controller.py                decision table, Wilson bounds, promotion gate, label-noise check
  tune.py                      controller threshold tuning on the tuning seeds / scenarios
  check.py                     pre-registered fresh test of the label-quality rule (seeds 200–204)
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
