# ShiftGuard-FM

**Drift-aware MLOps for foundation-model visual inspection.** A frozen foundation-model backbone
(DINOv2-S/14) turns each product image into an embedding; a small scikit-learn head decides
*accept*, *reject* or *send to human review*. Around it sits a full MLOps loop (DVC, MLflow,
Evidently, FastAPI, Streamlit, Docker, GitHub Actions, Colab) and a **controller** that answers the
question most drift monitors skip:

> The inputs changed. Should we retrain, alert, look closer, roll back, or do nothing?

Retraining on every drift alarm wastes effort when the change is harmless (a dimmer lamp) and can
make things worse when the new labels are bad or the new model ships broken. ShiftGuard-FM uses a
fixed, readable decision table, a promotion gate and automatic rollback. Its thresholds are tuned
on separate seeds and frozen, and it is evaluated in a **pre-registered confirmatory run**
([`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md), committed before the run): ten new seeds,
ten replayed production scenarios including three shift families no model had seen, one primary
comparison and five Holm-corrected secondaries with paired permutation tests.

**Result in one line:** ShiftGuard makes far fewer harmful updates than retraining on every drift
alarm (0.5 vs 5.7 per seed, all 10 seeds, p = 0.002), but it does **not** beat simply never
updating the model, which stays the baseline to beat.

**For an independent evaluator:** [`docs/EVALUATOR_REPORT.md`](docs/EVALUATOR_REPORT.md) covers the
design, what was tuned and pre-registered, the confirmatory results, the Colab reproduction, the
limitations, a reproduction checklist with expected outputs, where each claim lives, and which
parts were AI-assisted.

## Contents

- [Architecture](#architecture)
- [Tools and what each one does here](#tools-and-what-each-one-does-here)
- [Data and splits](#data-and-splits)
- [The controller](#the-controller)
- [Experiments](#experiments)
- [Headline results](#headline-results)
- [Demo](#demo)
- [Reproduce](#reproduce)
- [Serving and console](#serving-and-console)
- [Honest limitations](#honest-limitations)
- [Repository layout](#repository-layout)
- [Credits and licences](#credits-and-licences-of-what-this-project-uses)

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
| Google Colab | Independent reproduction (`notebooks/colab_reproduction.ipynb`): fetches the released features, checks their checksums, re-extracts DINOv2 on a GPU for a sample of images under every shift and compares, then reruns the whole pipeline. An executed copy from a T4 GPU is committed (`notebooks/colab_reproduction_executed.ipynb`): features reproduced and all six confirmatory differences matched |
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
retrains. 12 settings were tried; the cheapest (`perf_drop` 0.12, `max_feedback_noise` 0.15,
`min_gain` 0.0, tuning cost 322.0, tied with `min_gain` 0.02 and taken first in grid order) is
written to `results/tuning/selected.json` and was committed before the confirmatory run. The
remaining settings (drift test, window sizes, Wilson confidence, cooldown, watch window) are fixed
defaults, two of them Evidently's own.

Promotions and rollbacks are mirrored into the MLflow Model Registry (`champion`, `previous`).
Balanced accuracy is used instead of F1 because it does not move when the defect rate moves.

## Experiments

| ID | What | Where |
|---|---|---|
| E1 | Handcrafted features (colour histogram, LBP, HOG) + head | `train` stage |
| E2 | Frozen ResNet18 (ImageNet) + head | `train` stage |
| E3 | Frozen DINOv2-S/14 + head | `train` stage |
| E4 | E1–E3 + Platt calibration and a review band (10% of validation) | `train` stage (`+cal` rows) |
| Tuning | Controller thresholds chosen on tuning seeds 100–102 and differently configured scenarios, then frozen | `tune` stage |
| E5 | Drift-triggered retraining (`drift_only`) and the static model | `stream` stage |
| E6 | ShiftGuard controller | `stream` stage |
| E7 | Ablations: no gate, no rollback, no investigate step, no abstention, naive F1 trigger, no label-quality rule | `stream` stage |
| E8 | Failure injection: the first promoted model is deployed with a feature-order packaging bug | `stream` + `registry` stages |
| E9 | Held-out `heavy_blur` (defocus sigma 2.5), where retraining is expected to help | `stream` stage |
| E10 | Label-quality rule at 15% and 50% flipped labels | `check` stage |
| E11 | Three new shift families fixed before the run: `camera_shift`, `jpeg`, `lens_dirt` | `stream` stage |

Scenarios (24 batches × 25 parts, change at batch 8): `stable`, `lighting`, `prevalence`
(defects 10% → 35%), `blur`, `contaminated` (blur + 35% flipped feedback), `failed_update`
(blur + faulty deployment), `heavy_blur`, `camera_shift`, `jpeg` and `lens_dirt`. Every policy sees
exactly the same stream. All replay results use the 10 confirmatory seeds (300–309).

## Headline results

All numbers are copied from [`docs/RESULTS.md`](docs/RESULTS.md), which the `report` stage
generates from the files in `results/` (the confirmatory numbers also from
`results/confirmatory.json`). The production replay uses the **DINOv2-S/14** backbone.

**Confirmatory result** (pre-registered; per seed, each metric summed over the 10 scenarios;
paired differences over the 10 seeds; exact sign-flip permutation test, 95% bootstrap interval;
the five secondaries are Holm-corrected as one family; negative favours ShiftGuard)

| Comparison | Mean difference | 95% interval | Seeds lower / tied | p | Holm p | Verdict |
|---|---|---|---|---|---|---|
| **Primary:** harmful updates, ShiftGuard − drift-only | **−5.20** | [−6.20, −4.20] | 10 / 0 | 0.002 | n/a | **ShiftGuard better** |
| Decision errors, ShiftGuard − static | −26.6 | [−45.5, −3.5] | 8 / 0 | 0.051 | 0.102 | inconclusive |
| Decision errors, ShiftGuard − drift-only | −61.0 | [−91.3, −29.7] | 8 / 0 | 0.008 | 0.031 | ShiftGuard better |
| Unneeded retrains, ShiftGuard − drift-only | −5.6 | [−7.4, −3.6] | 8 / 2 | 0.008 | 0.031 | ShiftGuard better |
| Total cost, ShiftGuard − static | −3.1 | [−36.0, +38.8] | 6 / 1 | 0.902 | 0.902 | inconclusive |
| Total cost, ShiftGuard − drift-only | −247.0 | [−268.3, −221.9] | 10 / 0 | 0.002 | 0.010 | ShiftGuard better |

Total cost = decision errors + 25 × harmful updates + 10 × unneeded retrains (the cost fixed for
tuning). Per-seed totals over the suite (mean ± 95% t-interval):

| Policy | Decision errors | Harmful updates | Unneeded retrains | Verified labels used |
|---|---|---|---|---|
| **Static model (never update), the baseline to beat** | 688.9 ± 96.9 | 0 | 0 | 2990 |
| Retrain on every drift alarm | 723.3 ± 79.5 | 5.70 ± 0.83 | 6.70 ± 2.96 | 2990 |
| **ShiftGuard** | 662.3 ± 83.2 | 0.50 ± 0.51 | 1.10 ± 1.04 | 4254 |

**What this means.** ShiftGuard makes updating safe compared with drift-triggered retraining. It
is not shown to be better than never updating: its 26.6 fewer errors are inconclusive after
correction and its total cost is the same as the static model's. It also uses 42% more verified
labels, because its investigate step asks for them.

**Offline (test split, balanced accuracy, mean over the 10 seeds)**

| Backbone | Clean (AUROC) | Clean | Lighting | Blur | Heavy blur | Noise | Camera shift | JPEG | Lens dirt |
|---|---|---|---|---|---|---|---|---|---|
| Handcrafted (E1) | 0.845 | 0.760 | 0.760 | 0.599 | 0.527 | 0.660 | 0.655 | 0.539 | 0.735 |
| ResNet18, ImageNet (E2) | 0.905 | 0.832 | 0.793 | 0.635 | 0.565 | 0.680 | 0.750 | 0.519 | 0.717 |
| **DINOv2-S/14 (E3)** | **0.957** | **0.884** | **0.882** | **0.836** | **0.723** | **0.723** | **0.817** | **0.639** | **0.752** |

Platt calibration (E4) cuts DINOv2's calibration error on clean images from 0.067 to 0.018 (ECE).
Intervals are in `docs/RESULTS.md`.

**Exploratory results** (not pre-registered as hypotheses; uncorrected p; descriptions, not findings)

- **Six main scenarios:** the static model makes the fewest errors (323.8, ShiftGuard 339.1,
  drift-only 445.3; harmful updates 0, 0.5 and 3.6).
- **Heavy blur, where retraining should help:** static 100.4 errors, ShiftGuard 88.3 (no harmful
  update), drift-only 77.1 (0.7 harmful updates per run). ShiftGuard minus static −12.1 (better in
  6 seeds, tied in 3; p 0.031); ShiftGuard minus drift-only +11.2 (p 0.154). The gate blocked 10
  of ShiftGuard's 20 candidates.
- **New shift families:** together, ShiftGuard minus static −29.8 errors (p 0.027) and minus
  drift-only +34.0 (p 0.018), with 1.4 fewer harmful updates than drift-only. Lens dirt carries
  most of it (static 138.8, ShiftGuard 107.4, drift-only 86.3); camera shift is close to static
  (62.7 vs 64.3); on JPEG no policy helps (static 61.6,
  ShiftGuard 64.8, drift-only 62.4).
- **Contaminated feedback (35% flipped):** ShiftGuard 68.4 errors, static 61.4, drift-only 147.2
  (1.9 harmful updates). ShiftGuard matched static in 6 of 10 seeds; a harmful candidate passed the
  gate in 2 (seeds 306 and 309; in 309 rollback removed it, 83 errors vs 152 without rollback).
- **Faulty deployment:** ShiftGuard promoted the faulty artifact in 3 of 10 seeds (drift-only in
  all 10). Rollback removed it in 2 of the 3; in seed 308 that saved 21 errors (109 vs 130).
- **Label-quality rule (15% / 50% flipped labels):** ShiftGuard 67.0 / 74.9 errors, static 61.4,
  drift-only 98.3 / 179.1. Without the rule the errors are the same, but unneeded retrains rise
  from 0.3 to 1.7 / 1.4.
- **Ablations (whole suite):** without the gate, 14.1 fewer errors (p 0.16) but 0.8 more harmful
  updates (p 0.016); without the investigate step, 16.6 more errors (p 0.12) and 1,264 fewer
  labels; without abstention, 219 more errors; naive F1 trigger, 5.7 more unneeded retrains.
- **Evidently vs the controller's drift test:** agree on every window, by construction (same test,
  same rule, same columns), so this checks the implementation, not the rule.
- **Leakage audit:** 0 exact and 0 near duplicates across splits for all 13 seeds.

**Results that need explaining**

1. *Earlier claims that did not survive.* On the old development seeds, ShiftGuard had 70% fewer
   unneeded retrains than drift-only and looked better than static on heavy blur. The first is now
   confirmed (6.7 → 1.1, Holm p 0.031). The heavy-blur gain over static is only exploratory here.
   The old finding that the investigate step hurt reversed in sign and is not significant either way.
2. *Lighting drift is not flagged.* Over all 1,413 stream images Evidently finds drift on 35% of
   the PCA columns, under the 50% rule, and a 100-image window averages 8%. This does no harm:
   DINOv2 keeps 0.882 balanced accuracy under that lighting.
3. *Why ShiftGuard trails drift-only on strong shifts.* The tuning cost weighs a harmful update like
   25 wrong decisions and no tuning scenario contains a shift this strong, so the frozen settings
   favour caution. That is the price of the safety in the primary result.

Full tables, ablations, tuning grid and latency are in [`docs/RESULTS.md`](docs/RESULTS.md); the
write-up is [`docs/REPORT.md`](docs/REPORT.md).

## Demo

Screenshots of the real services, taken by the `screenshots` workflow on GitHub Actions against
the confirmatory run's MLflow database and results (nothing mocked; inputs on the `demo` branch).

![FastAPI docs](docs/images/api_docs.png)
FastAPI's interactive docs: every endpoint of the service.

![Prediction through Swagger UI](docs/images/api_predict.png)
A real `POST /predict` with a VisA pcb1 defect image: the champion embeds it with DINOv2 and returns `defect`.

![Streamlit inspect tab](docs/images/console_inspect.png)
The console's Inspect tab on the same image, served by the champion loaded from the MLflow registry.

![Scenario replay](docs/images/console_replay.png)
Scenario replay: accuracy of the deployed model per batch for static, drift-only and ShiftGuard on heavy blur, seed 300.

![Console registry tab](docs/images/console_registry.png)
Registry history from the `registry` stage (failed_update, seed 300): ShiftGuard made no promotion in this seed, so v1 stays champion.

![Evidently report in the console](docs/images/console_monitoring.png)
An Evidently drift report for blur: all 20 PCA columns drift.

![MLflow runs](docs/images/mlflow_runs.png)
MLflow runs of the offline experiments for the confirmatory seeds (60 runs).

![MLflow Model Registry](docs/images/mlflow_registry.png)
The MLflow Model Registry: `shiftguard-head` v1 with the `champion` alias. No `previous` alias exists
here, because the registry replay uses the pre-declared seed 300, where no candidate was promoted.
Promotion, `previous` and rollback are exercised by `tests/test_registry.py` on a temporary MLflow
store, and the registry state is exported to `results/registry_snapshot.json`.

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
`notebooks/colab_reproduction.ipynb` re-extracts a sample on a Colab GPU and compares; the executed
copy (`notebooks/colab_reproduction_executed.ipynb`, T4 GPU) reproduced the release for all 9
variants (200 images each, minimum cosine 1.0, largest absolute difference 0.0001), and its full
`dvc repro` gave all six confirmatory differences exactly. See "Independent reproduction on Colab"
in docs/RESULTS.md.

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

- **The static model is the baseline to beat, and ShiftGuard does not beat it.** Over the
  confirmatory suite the error difference is inconclusive and total cost is equal; on the six main
  scenarios static makes fewer errors. ShiftGuard's demonstrated value is making updates safe when
  they are attempted. Where updating is needed (heavy blur, lens dirt), drift-only retraining gets
  more accuracy than ShiftGuard, at the price of harmful updates.
- **Safety costs labels.** ShiftGuard used 42% more verified labels per seed (4,254 vs 2,990).
- **What was seen during development.** Seeds 0–4 and 200–204 and the six main scenarios were used
  while building the system; the label-quality rule and the gate fix were designed after seeing the
  contaminated scenario. That is why the confirmatory run uses new seeds and three new shift
  families, all fixed in a pushed commit before the run, and why only the pre-registered
  comparisons are treated as findings.
- **The published features were made on CPU runners; Colab checked a sample.** DINOv2 and ResNet18
  embeddings were extracted by the `extract-features` workflow on GitHub Actions, with DINOv2 pinned
  to one commit and its weights checked by SHA-256. On Colab (T4 GPU) the notebook re-extracted 200
  images under each of the 9 variants and matched the release (minimum cosine 1.0, largest absolute
  difference 0.0001), and a full `dvc repro` there gave all six confirmatory differences exactly.
  That is 1,800 of the 42,381 DINOv2 embeddings; the rest were not re-extracted on a GPU, and ResNet18 was
  only checked by checksum.
- **The release gate is a regression guard, not an estimate.** CI checks the champion on the clean
  validation split of seed 300, the data its threshold and calibration were fitted on. The test
  split is never exported.
- **Verified labels are replayed ground truth**, not a live QA station; contamination is simulated.
- **The faulty deployment is injected** (feature-order bug). The gate tests the candidate, not the
  packaged artifact, so it cannot see this fault; rollback is the only defence, and it removed the
  faulty model in 2 of the 3 seeds where it was promoted.
- **Synthetic shifts.** The new families (camera shift, JPEG, lens dirt) are image transforms, not
  recordings from a real line.
- **Stream sampling.** Each scenario draws its batches from the stream split with replacement, so
  the same image can appear more than once in a 600-part stream.
- **Ten seeds, one dataset.** Intervals are wide; most per-scenario differences are exploratory.
- **Latency.** 107 ms per image for DINOv2-S/14 plus 0.23 ms for the head on the 2-core GitHub
  Actions runner, batch size 1 (`results/latency_runner.json`); the development container timed
  random weights only.

## Repository layout

```
params.yaml, dvc.yaml          pipeline definition and every setting
src/shiftguard/
  data.py                      download, manifest, group-aware splits, leakage audit
  shifts.py                    deterministic shifts: lighting, blur, heavy blur, noise, camera shift, JPEG, lens dirt
  features.py                  handcrafted, ResNet18, DINOv2 feature extraction (pinned DINOv2 commit)
  fetch_features.py            download the feature release and check SHA-256 pins
  model.py                     sklearn head, calibration, threshold, review band, metrics
  train.py                     E1–E4 offline experiments (MLflow)
  drift.py                     K-S drift monitor on embedding PCA components
  controller.py                decision table, Wilson bounds, promotion gate, label-noise check
  tune.py                      controller threshold tuning on the tuning seeds / scenarios
  check.py                     label-quality rule at 15% and 50% flipped labels
  simulate.py                  E5–E11 production replay
  registry.py                  MLflow Model Registry: champion / previous aliases, rollback
  monitoring.py                Evidently reports and cross-check
  release_gate.py              CI quality gate
  benchmark.py                 latency
  stats.py                     paired sign-flip permutation test, bootstrap interval, Holm correction
  report.py                    results tables (docs/RESULTS.md, results/confirmatory.json)
  api.py                       FastAPI service
app/streamlit_app.py           console
notebooks/                     Colab reproduction (release download, GPU re-extraction check, full rerun)
                               and the executed copy from a T4 run
scripts/                       Docker smoke test, DINOv2 consistency check, demo screenshots
.github/workflows/             ci.yml, features.yml + publish-features.yml (embeddings release),
                               benchmark.yml (latency), screenshots.yml (demo images)
tests/                         pytest suite
docs/PREREGISTRATION.md        confirmatory protocol, committed before the run
docs/REPORT.md                 short project report
docs/images/                   demo screenshots
docs/REGISTRATION.md           title and abstract for registration
```

## Credits and licences of what this project uses

- **VisA dataset** (Amazon Science, `amazon-science/spot-diff`), released under CC BY 4.0. The feature
  release `features-v2` contains embeddings computed from VisA images and is shared under the same
  licence. Please cite: Y. Zou, J. Jeong, L. Pemula, D. Zhang, O. Dabeer, *SPot-the-Difference
  Self-Supervised Pre-training for Anomaly Detection and Segmentation*, arXiv:2207.14315, 2022.
- **DINOv2** (Meta AI, `facebookresearch/dinov2`, pinned commit in `params.yaml`), Apache License 2.0.
- **ResNet18** ImageNet weights from torchvision (BSD 3-Clause).
