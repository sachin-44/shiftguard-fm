# ShiftGuard-FM: Safe Model Updating for Foundation-Model Visual Inspection under Distribution Shift

Report for an independent evaluator.

ShiftGuard-FM is a drift-aware MLOps system for visual defect inspection with a frozen
foundation-model backbone (DINOv2-S/14; CLIP ViT-B/16 and SigLIP ViT-B/16 in later stages). It was
tested in thirty pre-registered stages, each committed before its runs and each on seeds never used
before. The next three paragraphs summarise the first eight stages; sections 5i to 5zc give the rest. In every stage where drift-triggered retraining does harm, its primary safety claim holds: it makes far fewer harmful model updates than
retraining on every drift alarm (v1: 0.5 vs 5.7 per seed; Amendment 1: 6.1 fewer per seed; lower on
all 10 seeds each time, p = 0.002), on a second dataset with real lighting changes (MVTec AD 2), with
three backbones, and on a different product (KSDD2, 6.7 fewer, Holm p 0.008). On Real-IAD, a real
change of camera position, the frozen drift trigger rarely fired, almost nothing retrained, and the
safety comparison was inconclusive (0.2 fewer, Holm p 1.000). Amendment 6 added a nearest-neighbour
drift test, declared before its runs and chosen on VisA tuning seeds only: it flagged 94.8% of
post-change checks on Real-IAD, and then ShiftGuard made 1.0 fewer harmful updates per seed than
drift-only retraining (10/10 seeds, Holm p 0.008); the earlier safety and cost results held on
VisA, MVTec AD 2 and KSDD2 with the new trigger. Because that test was designed after the
Real-IAD failure, Amendment 7 froze it and tested it on M2AD, a dataset that played no part in its
design, declared before any M2AD image was read: it flagged 94.4% of post-change checks after a
camera change and 96.9% after a lighting change, with no false alarms (10/10 seeds each, Holm
p 0.002), and ShiftGuard again made 1.0 fewer harmful updates per seed than drift-only retraining in
both (10/10, Holm p 0.016).

The original controller does **not** beat never updating once human labels are priced (Amendment 1:
+150 per seed, Holm p 0.018), because of the labels it buys. A first declared fix (Amendment 2,
`sg_patience`) halved the gap but static stayed cheaper (+60.9, Holm p 0.012). A second declared fix
(Amendment 3, `sg_review`: rule R5 widens human review instead of buying labels) is cheaper than
never updating on fresh seeds with DINOv2 (primary, −17.8 per seed, p 0.006), CLIP (−121.8),
SigLIP (−107.3) and on MVTec AD 2 (−21.9; Holm p 0.016 each), keeps the safety result and costs
243.8 less than the Drift Detection Method. It was designed after seeing earlier results, and its
cost gain with DINOv2 and on MVTec AD 2 comes from widened review rather than retraining (it ties
`unc_review` with DINOv2, Holm p 0.625, and `unc_review` is cheaper on MVTec AD 2). On KSDD2 its cost
advantage was inconclusive in Amendment 4 (Holm p 0.21) and significant in Amendment 6 (−80.5, Holm p
0.012). On Real-IAD it is cheaper than never updating by a small
margin (−3.6 per seed, 10/10 seeds, Holm p 0.008; −35.4 with the new drift test), again from review
alone (identical to `unc_review` on every seed); the same holds on M2AD (−43.7 and −52.0). An independent run on a Colab T4 GPU reproduced the
released DINOv2 features and all six v1 confirmatory differences exactly.

Every number below is copied from a file in the repository (public on GitHub).
The section "Where each claim lives" maps each claim to its file. The evaluator does not need to
trust this report: the checklist at the end regenerates every number.

## 1. Problem and fit to the course brief

**Problem.** A frozen foundation model makes it cheap to build an inspection classifier, but in
production the inputs change (lighting, focus, camera mount, compression, dirt on the lens).
Drift monitors raise alarms, yet many alarms are harmless, and retraining on every alarm can ship
a worse model when the feedback labels are bad or the new model is deployed with a fault. The
project asks: when inputs change, should the system retrain, alert, look closer, roll back or do
nothing?

**Course brief.** A Foundation Models MLOps project, team of 1 to 3, using scikit-learn, Colab,
GitHub, MLflow, DVC, FastAPI, Streamlit, Docker, GitHub Actions and Evidently. Each tool has a
real job here:

| Tool | What it does in this project | Where to look |
|---|---|---|
| PyTorch + DINOv2-S/14 | Frozen foundation-model feature extractor (768-d embedding) | `src/shiftguard/features.py` |
| scikit-learn | Head: scaler, PCA 128, logistic regression, Platt calibration, review band | `src/shiftguard/model.py` |
| DVC | 10-stage pipeline from download to report, all settings in `params.yaml` | `dvc.yaml`, `dvc.lock` |
| MLflow | Tracking of every offline run and replay; Model Registry with `champion` and `previous` aliases | `src/shiftguard/registry.py`, `results/registry_snapshot.json` |
| Evidently | Drift and performance reports; cross-check of the controller's drift test | `src/shiftguard/monitoring.py`, `results/monitoring_summary.json` |
| FastAPI | `/predict` service | `src/shiftguard/api.py`, `tests/test_api.py` |
| Streamlit | Console: inspect, replay, registry, monitoring | `app/streamlit_app.py`, `docs/images/` |
| Docker | Container with the DINOv2 weights baked in; smoke-tested in CI | `Dockerfile`, `scripts/smoke_predict.py` |
| GitHub Actions | Lint, 40 tests, release gate, DVC graph check, Docker smoke test; feature extraction; latency; screenshots | `.github/workflows/` |
| Google Colab | Reproduction by the student in a separate GPU environment (executed copy committed) | `notebooks/colab_reproduction_executed.ipynb` |

## 2. Design

A frozen DINOv2 backbone turns each image into an embedding. A calibrated scikit-learn head
accepts, rejects or sends the part to human review (10% of validation images fall in the review
band). A controller looks at signals a real line can see: its own predictions, embedding drift,
review rate, and verified labels that arrive two batches late.

| Rule | Condition (first match wins) | Action |
|---|---|---|
| R1 | During the watch window after a promotion, the new champion is worse than the previous one | Roll back |
| R2 | Accuracy looks degraded and the recent labels look unreliable | Alert on labels, do not retrain |
| R3 | Verified balanced accuracy dropped by more than `perf_drop` and the 80% Wilson bound is below baseline | Retrain a candidate |
| R4 | Defect rate moved 2x or more, accuracy stable | Alert production |
| R5 | Input drift, review rate doubled, or degradation during cooldown | Investigate: verify more labels |
| R6 | Otherwise | Continue |

A candidate is promoted only if it passes a gate: no loss of more than 0.03 balanced accuracy on
the golden set, at least `min_gain` over the champion on held-out recent labels, and a
cross-validated label-noise estimate no higher than `max_feedback_noise`. Promotions and
rollbacks are mirrored in the MLflow registry.

Three policies are compared on identical streams: **static** (the calibrated DINOv2 champion,
never updated), **drift_only** (retrain on every drift alarm, no gate) and **shiftguard**. Six
ablations remove one part each.

## 3. Data and leakage audit

- **Data:** VisA, six categories (pcb1, cashew, candle, chewinggum, fryum, capsules), 4,709
  images, 600 defective. Downloaded from the public AWS bucket by the pipeline.
- **Splits per seed:** train 1,885, validation 705, test 706, stream 1,413, stratified by
  category and label. Defects: 241, 89, 90, 180.
- **Leakage audit:** near-identical images (32x32 grey mean absolute difference below 2.0) are
  grouped and kept in one split. The dataset has 12 near-duplicate pairs and 0 exact duplicate
  groups; across splits there are 0 exact and 0 near duplicates for all 13 seeds used (10
  confirmatory, 3 tuning). The Colab run repeated the audit: "4709 images, defects=600, audit
  passed=True".
- **Shifts** are applied after splitting and are deterministic per image and seed: lighting,
  blur (sigma 1.0), noise, lighting + blur, heavy blur (sigma 2.5), and three new families fixed
  before any model saw them: camera shift (rotation up to 10 degrees, offset up to 12 px), JPEG
  quality 10, lens dirt (8 fixed spots, 70% darkening).
- **Category change:** pipe_fryum was in an earlier plan but failed the leakage audit before any
  model was run (384 of its 600 images chain into one near-duplicate group), so it was replaced by
  capsules (commit 1d52c20, before the confirmatory pre-registration).

## 4. What was tuned, what was frozen, what was pre-registered

| When (UTC, 14 Dec 2026) | Commit | What happened |
|---|---|---|
| 12:57 to 17:56 | 685010a to 2cf10c8 | Development on seeds 0 to 4 and 200 to 204 and the six main scenarios; two external reviews; bug fixes |
| 18:05 | 5348459 | `docs/PREREGISTRATION.md`: 10 new seeds, 3 new shift families, one primary and five secondary comparisons, analysis method |
| 18:29 | 8a1e8d6 | Thresholds tuned on seeds 100 to 102 and frozen in `results/tuning/selected.json`; the paired test code (`stats.py`) that implements the declared analysis |
| 18:50 to 18:52 | 3e95784, d5a5a29 | Feature release `features-v2` published and its SHA-256 pinned |
| 20:04 | 72f3ea7 | Confirmatory run on seeds 300 to 309, results committed |

**Tuned (on tuning seeds 100, 101, 102 only, with a differently configured stream):**
`perf_drop`, `gate.min_gain`, `gate.max_feedback_noise`, 12 settings, by a cost declared
beforehand (decision errors + 25 x harmful updates + 10 x unneeded retrains). Chosen: `perf_drop`
0.12, `max_feedback_noise` 0.15, `min_gain` 0.0, tuning cost 322.0. This tied with `min_gain`
0.02 and was taken first in grid order.

**Fixed defaults, not tuned:** drift test (KS on 20 PCA components, p < 0.05 on 50% of them,
Evidently's defaults), 4-batch drift window, 6-batch performance window, Wilson confidence 0.80,
cooldown 4 batches, watch window 4 batches.

**Not changed after pre-registration:** controller, gate, simulation and model code. Between the
pre-registration commit and the confirmatory results, `git diff 5348459 72f3ea7 -- src` shows
changes only to feature fetching, checksum pins, the registry stage, the new `stats.py`, the
report generator, and one error message in `simulate.py`. No result file has changed since the
confirmatory commit (`git diff --diff-filter=MD 72f3ea7 HEAD -- results/v1` is empty); later stages
wrote their own result files.

## 5. Confirmatory results (pre-registered)

Ten seeds (300 to 309), ten scenarios each, metric summed over the suite per seed, compared per
seed. Exact two-sided sign-flip permutation test over all 1,024 sign patterns; 95% percentile
bootstrap interval (10,000 resamples). Negative favours ShiftGuard.

| Comparison | Mean difference | 95% interval | Seeds lower | p | Holm p | Verdict |
|---|---|---|---|---|---|---|
| **Primary:** harmful updates, ShiftGuard minus drift_only | -5.20 | [-6.20, -4.20] | 10 of 10 | 0.002 | (single test) | ShiftGuard better |
| Decision errors, ShiftGuard minus static | -26.60 | [-45.50, -3.50] | 8 of 10 | 0.051 | 0.102 | Inconclusive |
| Decision errors, ShiftGuard minus drift_only | -61.00 | [-91.30, -29.70] | 8 of 10 | 0.008 | 0.031 | ShiftGuard better |
| Unneeded retrains, ShiftGuard minus drift_only | -5.60 | [-7.40, -3.60] | 8 of 10 (2 tied) | 0.008 | 0.031 | ShiftGuard better |
| Total cost, ShiftGuard minus static | -3.10 | [-36.00, +38.80] | 6 of 10 (1 tied) | 0.902 | 0.902 | Inconclusive |
| Total cost, ShiftGuard minus drift_only | -247.00 | [-268.30, -221.90] | 10 of 10 | 0.002 | 0.010 | ShiftGuard better |

Per-seed totals over the suite (mean ± 95% t-interval half-width):

| Policy | Decision errors | Harmful updates | Unneeded retrains | Total cost | Verified labels used |
|---|---|---|---|---|---|
| static | 688.9 ± 96.9 | 0.00 | 0.00 | 688.9 ± 96.9 | 2990 ± 21 |
| drift_only | 723.3 ± 79.5 | 5.70 ± 0.83 | 6.70 ± 2.96 | 932.8 ± 89.1 | 2990 ± 21 |
| shiftguard | 662.3 ± 83.2 | 0.50 ± 0.51 | 1.10 ± 1.04 | 685.8 ± 83.0 | 4254 ± 88 |

Decision errors per scenario (mean over 10 seeds; harmful updates in brackets where not zero).
These are exploratory, not claims:

| Scenario | static | drift_only | shiftguard |
|---|---|---|---|
| stable | 47.4 | 47.4 | 47.4 |
| lighting | 47.8 | 47.8 | 47.8 |
| prevalence | 44.3 | 44.3 | 44.3 |
| blur | 61.6 | 46.8 (0.6) | 59.4 |
| contaminated | 61.4 | 147.2 (1.9) | 68.4 (0.2) |
| failed_update | 61.3 | 111.8 (1.1) | 71.8 (0.3) |
| heavy_blur | 100.4 | 77.1 (0.7) | 88.3 |
| camera_shift | 64.3 | 52.2 (0.7) | 62.7 |
| jpeg | 61.6 | 62.4 (0.5) | 64.8 |
| lens_dirt | 138.8 | 86.3 (0.2) | 107.4 |

How to read this: ShiftGuard's advantage comes from refusing bad updates (contaminated labels,
faulty deployment). Where an update genuinely helps (blur, heavy blur, camera shift, lens dirt),
retraining on every alarm makes fewer errors than ShiftGuard, at the price of harmful updates.

## 5b. Amendment 1: fresh seeds, priced labels, a second dataset (pre-registered)

After two external reviews, the changes and the new analysis were written down and committed
before any new run ([`AMENDMENT_1.md`](AMENDMENT_1.md), commit `f8373aa`; provenance `c9a4b0b`).
Thresholds were re-tuned on tuning seeds 100–102 only and frozen (commit `9681ecd`) before the
confirmatory and external runs, which ran on GitHub Actions (runs 49582833088 and 49582838969).
The v1 results above stay reported unchanged.

The cost is now an **operational cost**: decision errors + 25 × harmful updates + 10 × unneeded
retrains + 0.1 × each verified label bought + 0.1 × each image sent to human review.

**Confirmatory, VisA, seeds 400–409** (one primary; nine secondaries Holm-corrected as one family)

| Comparison | Mean difference | 95% interval | Seeds lower | Holm p | Verdict |
|---|---|---|---|---|---|
| **Primary:** harmful updates, ShiftGuard minus drift_only | -6.1 | [-7.0, -5.4] | 10 of 10 | p 0.002 | ShiftGuard better |
| Cost, ShiftGuard minus static | +150.0 | [+132.2, +167.2] | 0 of 10 | 0.018 | ShiftGuard worse |
| Cost, ShiftGuard minus drift_gate_m | -90.0 | [-171.3, -10.6] | 8 of 10 | 0.205 | Inconclusive |
| Cost, ShiftGuard minus periodic_m | -109.2 | [-150.3, -71.6] | 10 of 10 | 0.018 | ShiftGuard better |
| Cost, ShiftGuard minus shadow_m | -39.9 | [-84.9, +3.0] | 6 of 10 | 0.246 | Inconclusive |
| Cost, ShiftGuard minus unc_review | +172.1 | [+152.9, +192.3] | 0 of 10 | 0.018 | ShiftGuard worse |
| Cost, sg_budget minus ShiftGuard | -111.3 | [-134.4, -88.6] | 10 of 10 | 0.018 | sg_budget better |
| Cost, sg_budget minus static | +38.7 | [+28.9, +47.7] | 0 of 10 | 0.018 | sg_budget worse |
| Errors, ShiftGuard minus static | -4.9 | [-15.2, +3.1] | 2 of 10 | 0.500 | Inconclusive |
| Harmful updates, ShiftGuard minus drift_gate_m | -1.0 | [-1.5, -0.5] | 7 of 10 | 0.062 | Inconclusive |

(`_m` = the baseline given ShiftGuard's own label count on the same seed and scenario.)

Mean per seed: static 927.5 cost, 569.2 errors, 3,005 labels; ShiftGuard 1,077.4, 564.3 errors,
0.2 harmful updates, 4,474 labels; sg_budget 966.1; unc_review 905.4 (518.2 errors, 866 reviews vs
577); drift_only 1,219.1 (6.3 harmful updates). unc_review is the only policy on the Pareto front.
Sensitivity (declared, exploratory): with labels and reviews free, ShiftGuard minus static is
+3.1 (p 0.69), so the cost gap is the labels.

**External, MVTec AD 2 (real lighting changes), seeds 500–509, VisA thresholds frozen:** harmful
updates, ShiftGuard minus drift_only -4.3 (Holm p 0.006, ShiftGuard better); cost, ShiftGuard
minus static +43.5 (Holm p 0.006, worse); cost, sg_budget minus static +21.6 (Holm p 0.016, worse).
Only 65% of stream images are distinct, and the starting model is weak (balanced accuracy ≈ 0.58).

**Leave one category out (unit = category, n = 6):** ShiftGuard had 8.2 fewer harmful updates
than drift_only in all six categories (p 0.031, Holm 0.094) and cost 123 more than static, worse in
5 of 6. With six units the smallest attainable Holm p is 0.094, so no LOCO comparison could be
confirmed. This was a design error in the amendment; it is reported, not repaired.

**Other declared checks:** the label-quality rule at 50% flipped labels (seeds 400–409, run after
the freeze): ShiftGuard 48.2 errors, static 47.6, drift_only 152.7. Independent drift check
(domain classifier on the full embedding): dimmer lighting flagged in 75% of windows (AUC 0.68)
where the KS rule flags 0%; clean windows AUC 0.49; agreement with the controller 0.81.

**Where the extra cost comes from** (exploratory, not pre-registered; `scripts/diagnostics.py`
reads the committed confirmatory runs, nothing refit): about +147 of the +150 is verified labels.
Under the five persistent shifts the controller's investigate rule (R5) fires in 79–90% of
post-change batches, but ShiftGuard promotes at most 0.7 models per run. On the same streams
drift_only makes 36.7 fewer errors than static under lens dirt (9 of 10 seeds, p 0.004) and 17.5
fewer under heavy blur (p 0.047). So the labels bought rarely turn into an update, and some
available gain is left untaken; the frozen accuracy-drop trigger (0.20) is the likely reason.

## 5c. Amendment 2: a declared fix for the label cost, a second backbone, every rule ablated (pre-registered)

[`AMENDMENT_2.md`](AMENDMENT_2.md) was committed and pushed (commit `5bba72d`) before any of its
runs; an erratum to Amendment 1 (`6e15b59`, also before the runs) records that Amendment 1's text
said an investigation labels two batches while its code used three. Fresh seeds 600–609 had never
been used. Full tables: [`RESULTS_AMENDMENT_2.md`](RESULTS_AMENDMENT_2.md);
`results/amendment2/analysis.json`.

**The fix.** `sg_patience` is ShiftGuard whose investigate rule does not re-open an investigation
within 8 batches of the last one unless the drift signal went quiet in between. The 8 was fixed in
advance (the 200-item payback horizon already declared for `sg_budget`), not tuned. Because the
idea came from the exploratory diagnosis on seeds 400–409, it was tested only on seeds 600–609.

**DINOv2, seeds 600–609:**

| Comparison | Mean difference | 95% interval | Seeds lower | p | Verdict |
|---|---|---|---|---|---|
| **Primary:** cost, sg_patience − ShiftGuard | **−65.0** | [−73.0, −57.0] | 10/10 | 0.002 | **sg_patience better** |
| Cost, sg_patience − static | +60.9 | [+49.5, +72.6] | 0/10 | Holm 0.012 | sg_patience worse |
| Cost, sg_patience − unc_review | +83.0 | [+72.8, +92.3] | 0/10 | Holm 0.012 | sg_patience worse |
| Cost, sg_patience − sg_budget | +22.8 | [+0.2, +44.3] | 4/10 | Holm 0.180 | inconclusive |
| Harmful updates, sg_patience − drift_only | −5.8 | [−6.7, −4.7] | 10/10 | Holm 0.012 | sg_patience better |
| Harmful updates, sg_patience − ShiftGuard | −0.1 | [−0.3, 0.0] | 1/10 | Holm 1.000 | safety kept (declared margin 0.5) |
| Errors, sg_patience − static | −15.1 | [−26.0, −5.7] | 8/10 | Holm 0.047 | sg_patience better |
| Replication: harmful updates, ShiftGuard − drift_only | −5.7 | [−6.5, −4.7] | 10/10 | 0.002 | ShiftGuard better |

Investigations per seed fell from 97.4 to 19.7 and labels from 4,367 to 3,718. With labels and
reviews free, sg_patience − static is −10.1 (8/10 seeds, p 0.016; declared sensitivity analysis),
so the remaining gap is the price of the labels behind the 15 fewer errors; the break-even label
price is about 0.014 (1.4% of one decision error). On MVTec AD 2 (exploratory, seeds already used
in Amendment 1) sg_patience − ShiftGuard was −12.5 and sg_patience − static +31.0.

**Ablations** (exploratory, unadjusted; each variant minus ShiftGuard on seeds 600–609): without
the investigate rule cost −135.2 [−152.8, −118.8], labels −1,357, errors +5.1 (interval includes
0); without review +140.2 (errors +218.9); without the label-noise check +12.0; without the
artifact check +7.0; naive trigger +5.6 (errors −31.3, p 0.057; harmful +0.4, more on 4 of 10
seeds); without R4 +3.0; without the whole gate +1.7 [−12.5, +19.3]; without rollback −2.4. Post
hoc (`scripts/posthoc_amendment2.py`, unadjusted): the gate behind the aggressive drift trigger
(drift_gate − drift_only) removes 5.2 harmful updates per seed [−6.2, −4.0], 10/10; ShiftGuard
without R5 − static cost −9.3 [−24.4, +5.7], p 0.30.

**CLIP ViT-B/16** thresholds were chosen by the unchanged tuning stage on seeds 100–102 and frozen
in `results/tuning_clip/selected.json` before the CLIP confirmatory runs (accuracy-drop trigger
0.16, periodic K = 12). On seeds 600–609 (Holm over 4):
harmful updates ShiftGuard − drift_only −7.1 [−8.3, −5.8], 10/10 seeds, p 0.008 (safety replicates);
cost ShiftGuard − static +123.5 [+87.7, +157.2], p 0.008 (worse); cost sg_patience − ShiftGuard
−97.9 [−134.1, −70.0], 10/10, p 0.008 (the fix replicates); cost sg_patience − static +25.5
[−14.8, +62.7], p 0.25 (inconclusive, lower on 2/10 seeds). Mean cost per seed: drift_gate 1,477.8
(lowest), unc_review 1,484.4, static 1,525.5, sg_patience 1,551.1, ShiftGuard 1,649.0. The CLIP head
is weaker (static 1,163.5 errors, drift_only 993.8), so retraining has more to recover. Post hoc and
unadjusted: drift_gate − static −47.8 [−118.5, +14.1], p 0.25; drift_gate − unc_review −6.6, p 0.87.
Ablations as for DINOv2, except that removing the gate from ShiftGuard adds 1.1 harmful updates per
seed [+0.5, +1.7] and the naive trigger makes 74.5 fewer errors (p 0.004) at +0.6 harmful. We read
this as a boundary of "refrain by default" (it holds when the backbone absorbs the shift), not a
reversal: no retraining policy beat static significantly with either backbone.

## 5d. Amendment 3: review instead of labels, a third backbone, an established baseline (pre-registered)

Declared in [`AMENDMENT_3.md`](AMENDMENT_3.md) (commit 4e4c264, 16 Dec 2026 19:40 UTC) before any of
its runs. New: `sg_review` (ShiftGuard whose rule R5 widens the review band instead of buying
labels), the Drift Detection Method (Gama et al., 2004) alone (`ddm`) and behind the gate
(`ddm_gate`), a third backbone (SigLIP ViT-B/16, thresholds chosen by the unchanged tuning stage on
seeds 100–102 and frozen in `results/tuning_siglip/selected.json`), fresh VisA seeds 700–709 and
fresh MVTec AD 2 seeds 510–519. One Holm family of eight tests, the primary unadjusted; a declared
safety margin of 0.5 harmful updates for `sg_review` against ShiftGuard.

| Data | Comparison | Mean difference | 95% interval | Seeds lower | p | Verdict |
|---|---|---|---|---|---|---|
| DINOv2, VisA | **Primary:** Cost, sg_review − static | −17.8 | [−25.3, −9.5] | 9/10 | 0.006 | sg_review better |
| DINOv2, VisA | Cost, sg_review − unc_review | +3.9 | [−1.4, +10.3] | 2/10 | Holm 0.625 | inconclusive |
| DINOv2, VisA | Harmful updates, sg_review − drift_only | −6.7 | [−7.4, −6.1] | 10/10 | Holm 0.016 | first better |
| DINOv2, VisA | Harmful updates, sg_review − ShiftGuard | +0.1 | [0.0, +0.3] | 0/10 | Holm 1.000 | safety kept |
| DINOv2, VisA | Cost, sg_review − ddm | −243.8 | [−354.1, −140.1] | 10/10 | Holm 0.016 | first better |
| CLIP, VisA | Cost, sg_review − static | −121.8 | [−155.2, −89.4] | 10/10 | Holm 0.016 | first better |
| SigLIP, VisA | Cost, sg_review − static | −107.3 | [−134.7, −80.6] | 10/10 | Holm 0.016 | first better |
| SigLIP, VisA | Harmful updates, ShiftGuard − drift_only | −6.6 | [−7.8, −5.3] | 10/10 | Holm 0.016 | first better |
| DINOv2, MVTec AD 2 | Cost, sg_review − static | −21.9 | [−35.3, −9.9] | 9/10 | Holm 0.016 | first better |
| DINOv2, KSDD2 | Harmful updates, ShiftGuard − drift_only | −6.7 | [−7.7, −5.7] | 10/10 | Holm 0.008 | first better |
| DINOv2, KSDD2 | Cost, sg_review − static | −74.9 | [−154.6, −11.6] | 6/10 | Holm 0.211 | inconclusive |
| DINOv2, KSDD2 | Cost, sg_review − unc_review | −55.8 | [−114.2, −12.0] | 5/10 | Holm 0.211 | inconclusive |
| DINOv2, KSDD2 | Harmful updates, sg_review − drift_only | −6.8 | [−7.7, −5.8] | 10/10 | Holm 0.008 | first better |
| DINOv2, Real-IAD | Harmful updates, ShiftGuard − drift_only | −0.2 | [−0.5, 0.0] | 2/10 | Holm 1.000 | inconclusive |
| DINOv2, Real-IAD | Cost, sg_review − static | −3.6 | [−5.5, −2.0] | 10/10 | Holm 0.008 | first better |
| DINOv2, Real-IAD | Cost, sg_review − unc_review | 0.0 | [0.0, 0.0] | 0/10 | Holm 1.000 | identical |
| DINOv2, Real-IAD | Harmful updates, sg_review − drift_only | −0.2 | [−0.5, 0.0] | 2/10 | Holm 1.000 | inconclusive |

Totals per seed (cost; `results/amendment3/analysis.json`): DINOv2 unc_review 887.3, sg_review
891.2, static 909.0, ShiftGuard 1,047.2, ddm 1,134.9, drift_only 1,215.3; CLIP sg_review 1,715.2
(lowest), static 1,837.0; SigLIP sg_review 1,409.5 (lowest), unc_review 1,474.9, static 1,516.8,
ShiftGuard 1,594.2; MVTec AD 2 unc_review 905.4 (lowest), sg_review 914.4, static 936.3.

What does **not** favour us, stated as plainly as the wins:

- With DINOv2, `sg_review` ties widened review alone (+3.9, Holm p 0.625), so its gain there is
  review, not retraining. On MVTec AD 2 widened review alone is cheaper (905.4 against 914.4) with
  identical decision errors.
- At a label and review price of 0.2 (declared 0.1) `sg_review` is +10.6 more expensive than static
  with DINOv2 (p 0.062); with CLIP and SigLIP it stays cheaper (−84.3, −80.3).
- With CLIP and SigLIP `sg_review` also beats `unc_review` (−48.0 and −65.4 per seed, p 0.031 and
  0.004), but these two comparisons were not declared (`results/amendment3/posthoc.json`), so they
  are hypotheses for a next stage, not findings.
- The harmful-update-weight sensitivity (0, 10, 50) was added to the analysis code on 16 Dec at
  20:09 UTC, after the first Amendment 3 jobs had finished; it is exploratory. The sign of
  `sg_review` − static does not change at any weight.

## 5e. Amendment 4: a different product, thresholds frozen (pre-registered)

Declared in [`AMENDMENT_4.md`](AMENDMENT_4.md) (commit b8e7923, 16 Dec 2026 19:45 UTC) before any
run: KolektorSDD2 (3,335 images, 356 defective; leakage audit `results/leakage_audit_ksdd2.json`),
VisA thresholds unchanged, seeds 800–809, a Holm family of four. A data note added before any KSDD2
feature or policy run excludes two stray duplicate files (`train/10301 (copy).png` and its mask).
Safety replicates (ShiftGuard 6.7 fewer harmful updates than drift_only, 10/10, Holm p 0.008).
`sg_review` had the lowest mean cost (797.8; static 872.6, unc_review 853.6), but both cost tests
are inconclusive (−74.9 and −55.8, Holm p 0.21, lower on 6/10 and 5/10 seeds). Their bootstrap
intervals exclude zero because a few seeds saved a lot; the declared exact test decides, so we do
not claim a cost advantage on KSDD2. Full tables:
[`RESULTS_AMENDMENT_3.md`](RESULTS_AMENDMENT_3.md), [`RESULTS_AMENDMENT_4.md`](RESULTS_AMENDMENT_4.md).

## 5f. Amendment 5: a real camera change, thresholds frozen (pre-registered)

Declared in [`AMENDMENT_5.md`](AMENDMENT_5.md) (commit c78365d, 17 Dec 2026 14:56 UTC) before any
Real-IAD data was downloaded; a data note (commit 95783b2, 17:46 UTC) recorded the inspected layout
before any feature was computed. Real-IAD (`realiad_256`, all 30 products, 151,050 images, 51,329
defective) photographs each object from five fixed camera positions. Positions 1–3 supply training,
validation, test and the pre-change stream; at the change the stream switches to positions 4–5.
VisA thresholds unchanged, seeds 900–909, the same Holm family of four as Amendment 4. The data is
licensed for research only, so no image, file list or feature is in the repository; only aggregates
are (`results/amendment5/realiad/`).

Result, stated plainly: the camera change is real (never-update balanced accuracy 0.749 on positions
1–3, 0.694 after the change), but the drift monitor with VisA thresholds rarely sees it (share of
drifted components 0.21 on average after the change against a threshold of 0.5; 1.5% of 480
post-change batches flagged). Drift-only retraining retrained 0.4 times per seed, so both safety
tests are inconclusive (−0.2, Holm p 1.000): the safety claim is neither confirmed nor refuted here.
`sg_review` is cheaper than never updating (−3.6 per seed, [−5.5, −2.0], 10/10, Holm p 0.008), about
0.5% of the total, and only through review: it made the same decisions as `unc_review` on every
seed. ShiftGuard without review costs more than never updating (+18.4, exploratory), from the labels
its investigate step buys. The diagnostics were added after the run and are exploratory. Full
tables: [`RESULTS_AMENDMENT_5.md`](RESULTS_AMENDMENT_5.md).

## 5g. Amendment 6: a drift test that sees the camera change (pre-registered)

Declared in [`AMENDMENT_6.md`](AMENDMENT_6.md) (commit d779207, 18 Dec 2026 12:24 UTC) before any of
its runs (the first was dispatched at 12:24 UTC, after the push). Why: with 30 products pooled, the
K-S rule's top principal components mostly separate products, so a camera move that shifts every
image a little away from its own product barely shows. The new test measures each image's cosine
distance to its nearest training embedding and compares the window's median with medians of
resampled windows of the same size from held-out reference images (calibration half of validation);
drift if p < 0.01. The trigger becomes K-S rule OR this test, so every earlier alarm is kept. Its
three settings (k = 1, median, α = 0.01) were chosen among eight variants on VisA tuning seeds
100–102 only (`scripts/design_nn_drift.py`, `results/amendment6/design_tuning_seeds.json`); two
disclosures: it was designed after seeing Amendment 5, and the design table includes `heavy_blur`,
which the first pre-registration held out from design. Fresh seeds 1000–1009 on all four datasets.

Result, stated plainly: the declared check passed. On Real-IAD the trigger flagged 94.8% of
post-change checks (the K-S rule alone 0.0%), with 0.6% false alarms before the change; no dataset
exceeded the declared 5% false-alarm limit (largest 4.7%, MVTec AD 2). With the trigger firing,
`drift_only` retrained 12.1 times per seed on Real-IAD and made 1.0 harmful update per seed;
ShiftGuard never retrained and made none (−1.0, 10/10, Holm p 0.008), so the safety claim, untested
in Amendment 5, now holds on a real camera change. The gate alone also prevented that harm
(`drift_gate`: 0.0). No retraining policy made fewer decision errors than never updating; only
widened review did. `sg_review` cost 35.4 less than never updating ([−39.4, −31.4], 10/10, Holm
p 0.008), again identical to `unc_review` on every seed. Family B (six tests, Holm): the safety and
cost results held on VisA (−6.5, −13.6), MVTec AD 2 (−4.9, −51.5) and KSDD2 (−7.7, −80.5; all Holm
p 0.012), including the KSDD2 cost comparison that was inconclusive in Amendment 4. Amendment 5's
result is kept as reported. Full tables: [`RESULTS_AMENDMENT_6.md`](RESULTS_AMENDMENT_6.md).

## 5h. Amendment 7: the frozen drift test on data it never saw (pre-registered)

Declared in [`AMENDMENT_7.md`](AMENDMENT_7.md) (commit c5e2d14, 18 Dec 2026 14:05 UTC) before any
M2AD image was downloaded, decoded or embedded. Why: the Amendment 6 test was designed after seeing
the Real-IAD failure, so its success there could reflect that history. The design history cannot
change, so the test was frozen exactly as committed in 9150812 (combined trigger, k = 1, median,
α = 0.01, every controller setting) and tested on data that played no part in designing or choosing
it. Data: M2AD (Cao et al., 2025, arXiv:2505.10996; Hugging Face `ChengYuQi99/M2AD` at a pinned
revision, Apache-2.0), 119,760 images of 10 products, each specimen photographed from 12 views under
10 illuminations. Two worlds: a camera change (views 1–6 before, 7–12 after, every illumination on
both sides) and a lighting change (illuminations 1–5 before, 6–10 after, every view on both sides).
Fresh seeds 1100–1109. Family C (two tests, Holm): the check catches the change if the never-update
policy's post-change flagged share exceeds 50% (one-sided exact sign-flip test over seeds); too noisy
if it flags over 5% before the change. Family D (eight tests, Holm): Amendment 6's four Real-IAD
comparisons in each world. The first job, at 14:05 UTC from c5e2d14, read only the annotation archive, one category's file list and
one image's size, and embedded nothing; a data note with the job code followed in 7219009 (14:08 UTC), and the
images were first read by the feature jobs after that. Only aggregates are published.

Result, stated plainly: the declared check passed in both worlds. It flagged 94.4% of post-change
checks after the camera change (lowest seed 91.7%; K-S rule alone 0.0%) and 96.9% after the lighting
change (lowest seed 93.8%; K-S rule alone 25.0%), with 0.0% before either (Holm p 0.002 for both).
Family D: ShiftGuard − `drift_only` harmful updates −1.0 in both worlds (10/10, Holm p 0.016);
`sg_review` − never updating cost −43.7 ([−46.7, −40.3]) and −52.0 ([−58.2, −46.2]), 4.7% and 5.3%
(10/10, Holm p 0.016); `sg_review` − `unc_review` 0.0, identical on every seed (Holm p 1.000), so
the saving comes from review, not retraining. Exploratory and unfavourable: on the lighting change,
retraining on every alarm cut decision errors from 847.4 to 766.5 per seed, a gain the gated
policies gave up, though its labels made `drift_only` 49.8 more expensive than never updating;
ShiftGuard without the review change cost 22.1 and 20.2 more than never updating. Both changes are
sudden changes of a whole condition; slow or partial changes remain untested. A citation slip in the
declaration (it names the M2AD paper as "Cheng et al."; the first author is Cao) is corrected in a
dated note at the end of `AMENDMENT_7.md`, not by editing the declaration. All earlier results are
kept as reported. Full tables: [`RESULTS_AMENDMENT_7.md`](RESULTS_AMENDMENT_7.md).

## 5i. Amendment 8: slow and partial changes, cost-aware review (pre-registered)

Declared in [`AMENDMENT_8.md`](AMENDMENT_8.md) (commit 92604cd, 18 Dec 2026 15:54 UTC) before any
run on its seeds; the declared runs started from that commit at 15:54 UTC. Why: two gaps a strict
reviewer would raise. Every change so far switched a whole condition at once, and the cost saving
was small where the head is strong or the data real (0.5% on Real-IAD, 5.3% on M2AD). A diagnosis on
VisA tuning seeds 100–102 only traced the small saving to the fixed review band. What was added:

- **Slow and partial changes** on every dataset. Slow: the share of shifted items rises from 1/8 to
  all over eight batches after the change. Partial: a fixed 30% of items are shifted. On VisA and
  KSDD2 for blur, lighting and camera shift; on MVTec AD 2, Real-IAD and M2AD for their real change.
  Every earlier scenario draws exactly the same stream as before (tested).
- **Chow's reject rule** (Chow, 1970) added to the review band: an item also goes to review when its
  calibrated chance of a wrong automatic decision exceeds c = review price / error price = 0.1. No
  free parameter. Added as a `_chow` variant of every policy and applied to every promoted model.
- **Eight combinations** (VisA with DINOv2, CLIP and SigLIP; KSDD2; MVTec AD 2; Real-IAD; M2AD camera
  and lighting), fresh seeds 1200–1209, all on free CPU runners. Families: E (cost, `sg_chow` −
  `static`, 8 tests), F (on slow and partial changes only: cost, `sg_chow` − `static`, and harmful
  updates, `sg_chow` − `drift_only_chow`; 16 tests), G (cost, `sg_chow` − `static_chow`,
  two-sided, no direction claimed; 8 tests). Holm within each family.

Result, stated plainly. E: `sg_chow` cost 34.3% to 63.0% less than never updating on all eight
combinations, 10/10 seeds each (Holm p 0.016); `sg_review` saved 0.9% to 7.0% on the same runs. F: on
slow and partial changes alone it was cheaper on all eight (Holm p 0.031), and made 1.4 to 3.2 fewer
harmful updates per seed than `drift_only_chow` on VisA with all three backbones, on KSDD2 and on
MVTec AD 2 (Holm p ≤ 0.039); on Real-IAD and M2AD retraining on an alarm made no harmful update
under these changes, so the comparison is inconclusive there. G, unfavourable to the controller:
never updating with the same rule cost the same on every seed on Real-IAD and M2AD, was not
significantly different on VisA and MVTec AD 2, and on KSDD2 was cheaper (the controller cost 22.4
more per seed, 0/10 seeds lower, Holm p 0.016). So the saving comes from the rule, not from
retraining. The rule sends 69.0% of items to people on Real-IAD and 94.2% / 93.8% on M2AD; reviewing
every item would cost 89.8 per run there, slightly less than `sg_chow` (91.1, 90.0). The frozen drift
check flagged 56.0% to 82.5% of checks after a slow change and 18.1% to 75.8% after a partial one,
at most 3.0% before any change. Disclosed in the declaration: the rule was chosen after a prototype
on tuning seeds 100–102, and one MVTec AD 2 seed-100 smoke check. An exploratory run with a dearer
review (0.3) was added after the first M2AD jobs finished; it is described in a dated note in
`AMENDMENT_8.md` and reported as exploratory (section 7). All earlier results are kept as reported.
Full tables: [`RESULTS_AMENDMENT_8.md`](RESULTS_AMENDMENT_8.md).

## 5j. Amendment 9: can retraining save cost beyond the rule? (pre-registered)

Declared in [`AMENDMENT_9.md`](AMENDMENT_9.md) (commit efe659a, 18 Dec 2026 17:59 UTC) before any run on its
seeds. A first launch stopped before producing any result because the split files lacked the new seeds;
the fix (commit 74e0b84) changed no design and is noted in the declaration. Design on tuning seeds
100–102 only. Families: H (cost, `sg_learn` − `static_chow`, every scenario, two-sided, 8 tests) and I
(strong shifts: cost vs `static_chow`; all scenarios: cost vs `periodic_learn`, harmful updates vs
`drift_gate_learn`; 20 tests). Holm within each family.

Result, stated plainly. Amendment 9 tried to give retraining a cost role beyond the rule: candidates
also learn from the items the rule sends to review (the reviewer's label, at no extra price), a new
rule retrains when the projected cost would exceed the price of one retrain, and the gate compares
costs under the rule instead of balanced accuracy. Declared before its runs (fresh seeds 1300–1309,
same eight combinations), the result is mostly unfavourable. Over all changes, `sg_learn` was not
cheaper than never retraining with the rule on any combination (mean per-seed differences −17.3 to
+23.2, all inconclusive). Under strong shifts (heavy blur, JPEG, lens dirt) it was 21.2 cheaper per
seed on KSDD2 (10/10 seeds, Holm p = 0.039) and cheaper on 8 or 9 of 10 seeds with each VisA
backbone, not significant after correction (Holm p 0.064 to 0.195). It cost 52.7 to 266.3 less per
seed than retraining on a schedule with the same labels on all eight (10/10 seeds, Holm p = 0.039);
harmful updates against retraining on every alarm were inconclusive (Holm p ≥ 0.156). With an
unneeded retrain priced at zero (declared secondary analysis) it was cheaper than the rule with
CLIP, SigLIP and on KSDD2 (uncorrected p ≤ 0.018), so its losses come from unneeded retrains.
Descriptive: the verified labels bought for monitoring are unused by a never-retrain policy; without
them the rule alone would cost 22.3 to 61.4 per run instead of 52.3 to 91.1.

With 20 tests in family I and ten seeds, only a result in the same direction on all ten seeds can pass
Holm correction. All earlier results are kept as reported. Full tables:
[`RESULTS_AMENDMENT_9.md`](RESULTS_AMENDMENT_9.md).

## 5k. Amendment 10: a longer deployment, and the labels (pre-registered)

Declared in [`AMENDMENT_10.md`](AMENDMENT_10.md) (commit 058cf9e, 19 Dec 2026) before any run on its seeds;
the split files for its seeds were generated in the same commit. Designed on tuning seeds 100–102 after
seeing Amendment 9's results; three designs rejected there (a label-free trigger, labels on demand,
fewer labels) are reported in the declaration. Families: J (cost, `sg_cost` − `static_chow`, every
scenario, two-sided, 8 tests) and K (cost under strong shifts, 4 tests; unneeded retrains, `sg_cost` −
`sg_learn`, 8 tests). Holm within each family.

Result, stated plainly. Amendment 10 asked whether retraining pays over a longer deployment. Every
earlier stream gave a retrain at most 400 images to pay back; Amendment 10 used streams three times
as long (72 batches) and `sg_cost`, which retrains only on cost evidence, never on the accuracy
alarm. Declared before its runs (fresh seeds 1400–1409, same eight combinations): `sg_cost` cost
2.1% to 13.0% less than never retraining with the rule on VisA with all three backbones and on KSDD2
(8 to 10 of 10 seeds, Holm p 0.016 to 0.039), and less under strong shifts on all four (Holm p ≤
0.035); it made fewer unneeded retrains than `sg_learn` on seven of eight (Holm p ≤ 0.047). Against
us: it cost 2.4% more on MVTec AD 2 (0/10 seeds lower, Holm p = 0.027) and was inconclusive on
Real-IAD and M2AD, where retraining barely changed the decision errors. And the rule that buys no
monitoring labels (`static_free`) was cheaper than every policy that buys them, by 32.7% to 53.5%
against the rule with labels: the labels cost 90.0 to 90.4 per run, more than any retrain saved.A follow-up attempt to retrain on far fewer labels lost to the rule without labels on tuning seeds,
and was stopped before any fresh-seed run (`docs/AMENDMENT_11_DESIGN.md`); post hoc, retraining
would break even with that rule only if a label cost at most 0.034 instead of 0.1 (VisA, CLIP), and
never on the real-shift datasets.

All earlier results are kept as reported. Full tables:
[`RESULTS_AMENDMENT_10.md`](RESULTS_AMENDMENT_10.md).

## 5l. Amendment 12: a tested model of when retraining and labels pay (pre-registered)

Model fitted on tuning seeds only (tooling in commit b797910; design runs and predictions committed in
5cfdce5, 20 Dec 2026) before any run on seeds 1500–1509. Family L: cost, `sg_cost` − `static_chow`, at 144
batches, two-sided, Holm (8 tests); the declared prediction criterion is given below.

Result, stated plainly. Amendment 12 turned these results into a model an operator can check in
advance. The cost difference between two policies is modelled as linear in the batches after the
change, D(L) = a + b(L − 8): retraining beats the rule with labels beyond L* = 8 − a/b batches when
b < 0, and can beat the rule without labels only if it saves more per batch than the labels it buys
(0.1 × 0.5 × 25 = 1.25). Fitted on tuning seeds 100–102 at 24 and 72 batches, it gave break-even
lengths of 19.0 to 31.6 batches on VisA and KSDD2 and per-batch savings of at most 0.54, so it
predicted that `sg_cost` never beats `static_free`. Its predictions for 144 batches were declared
with 95% intervals and a criterion (at least 13 of 16 inside, no wrong sign where an interval
excludes zero). On fresh seeds 1500–1509, 15 of 16 fell inside; the miss was M2AD camera, predicted
exactly zero because no tuning seed retrained there. The model is supported. At 144 batches
`sg_cost` cost 7.7% to 16.8% less than the rule with labels on VisA with all three backbones and on
KSDD2 (Holm p ≤ 0.029), and stayed far dearer than the rule without labels. The intervals, fitted on
three seeds, were wide, so this checks direction and size, not precision.

Full tables: [`RESULTS_AMENDMENT_12.md`](RESULTS_AMENDMENT_12.md).

## 5m. Amendment 13: the model refitted on ten practice seeds (pre-registered)

Declared in [`AMENDMENT_13.md`](AMENDMENT_13.md) (commit 385d880, 20 Dec 2026) with the fitted predictions,
before any run on seeds 1600–1609. Family M: cost, `sg_cost` − `static_chow`, at 216 batches, two-sided,
Holm (8 tests); the same prediction criterion as Amendment 12.

Result, stated plainly. Amendment 13 refitted the same model on ten practice seeds (110–119, never
used before), added a declared interval floor of one chance retrain (the fix for the M2AD camera
miss), and tested it at 216 batches, three times the longest fitted length, on fresh seeds
1600–1609. 14 of 16 observed means fell inside their 95% intervals and all 12 signed predictions
were right, so the declared criterion was met. Both misses were VisA with CLIP, where retraining
saved more than the linear model predicted. `sg_cost` cost 6.8% to 16.9% less than the rule with
labels on VisA with all three backbones and on KSDD2 (Holm p ≤ 0.020), was inconclusive elsewhere,
and was far dearer than the rule without labels everywhere.

Full tables: [`RESULTS_AMENDMENT_13.md`](RESULTS_AMENDMENT_13.md).

## 5n. Amendment 14: a learning-curve variant of the model (pre-registered)

Declared in [`AMENDMENT_14.md`](AMENDMENT_14.md) (commit 84de4f6, 20 Dec 2026) with the fitted predictions,
before any run on seeds 1700–1709. Family N: cost, `sg_cost` − `static_chow`, at 216 batches, two-sided,
Holm (8 tests); the same prediction criterion; and a declared test that the fix helps (lower mean error
AND VisA CLIP inside its interval).

Result, stated plainly. Amendment 14 tried to fix that miss with a learning-curve term: on the
practice seeds, run also at 144 batches, the saving per batch kept growing after 72 batches on every
part, so the model took the saving per batch from the latest fitted segment (72 to 144 batches). On
fresh seeds 1700–1709 at 216 batches it met the same criterion (13 of 16 inside, 0 of 13 signed
predictions wrong) with a lower mean error than the linear model (18.5 against 24.8 per run), and it
correctly predicted that retraining would now also pay on MVTec AD 2's real lighting change (4.8%
cheaper, Holm p = 0.016). But it still under-predicted VisA with CLIP (−145.9 observed, −52.4
predicted), so its declared test of fixing that miss failed.

Full tables: [`RESULTS_AMENDMENT_14.md`](RESULTS_AMENDMENT_14.md).

## 5o. Amendment 15: a per-deployment early-warning model (pre-registered)

Declared in [`AMENDMENT_15.md`](AMENDMENT_15.md) (commit 8c97ece, 20 Dec 2026) with the fitted model,
before any run on seeds 1800–1809. Family O: cost, `sg_cost` − `static_chow`, at 288 batches, two-sided,
Holm (8 tests); criteria C1 (at least 7 of 8 part means inside, no wrong sign), C2 (at least 80% of
deployments inside their own interval) and C3 (Spearman at least 0.5 on at least 4 of the 5 parts where
retraining pays).

Result, stated plainly. Amendment 15 predicted each deployment from its own first 24 batches instead of from a population
mean, because the CLIP miss came from a few seeds where the never-retrain model was hit hard by JPEG
and heavy blur. The verified labels also score the old model, so the early cost difference is
observable; the model D(L) = D(24) + (α + β·D(24)/16)(L − 24) was fitted per part on 40 seeds
already used and declared before any run on fresh seeds 1800–1809 at 288 batches. All three declared
criteria were met: 8 of 8 part means inside their 95% intervals (VisA with CLIP −272.1 observed,
−272.8 predicted), 73 of 80 deployments inside their own intervals, and a Spearman correlation of at
least 0.5 on 4 of the 5 parts where retraining pays (MVTec AD 2: −0.02, no better than chance).
`sg_cost` cost 4.6% to 25.9% less than the rule with labels on VisA, KSDD2 and MVTec AD 2 (Holm p ≤
0.023), 0.3% more under M2AD lighting (as predicted), and more than the rule without labels
everywhere. The fitting seeds include Amendment 14's test seeds and the model form was chosen after
seeing that miss; the test seeds were new.

Full tables: [`RESULTS_AMENDMENT_15.md`](RESULTS_AMENDMENT_15.md).

## 5p. Amendments 16 and 17: how to adapt (pre-registered)

Declared in [`AMENDMENT_16.md`](AMENDMENT_16.md) (commit c55d3bf) and [`AMENDMENT_17.md`](AMENDMENT_17.md)
(commit 7dbeac8, recipes chosen on practice seeds 100–101 only) before any run on seeds 1900–1904 and
1905–1909. Families P and Q: shifted-split balanced accuracy, paired over seed-shift units, Wilcoxon,
two-sided, Holm.

Result, stated plainly. Amendments 16 and 17 asked how the model should adapt once a shift is confirmed. With the same 200
labelled shifted images for every method (VisA, heavy blur and JPEG), refitting the head on frozen
DINOv2 features raised shifted balanced accuracy from 0.666 to 0.782 (10 of 10 units, Holm p =
0.008); default-recipe LoRA (0.568), full fine-tuning (0.717) and CLIP zero-shot prompts (0.587) did
worse. Because the default LoRA recipe failed to learn on several units, Amendment 17 chose recipes
on practice seeds and tested them on fresh seeds 1905–1909: tuned LoRA beat the refit by 0.026 (95%
CI 0.008 to 0.046, 8 of 10 units, Holm p = 0.098) at 694 times the training compute and a 33 times
larger registry artifact, so the declared rule that the refit is enough was not met; full fine-
tuning did not beat the refit. The refit stays ShiftGuard's default; a LoRA candidate can go through
the same gate where compute is cheap.

Full tables: [`RESULTS_AMENDMENT_16.md`](RESULTS_AMENDMENT_16.md), [`RESULTS_AMENDMENT_17.md`](RESULTS_AMENDMENT_17.md).
Course material: [`PROPOSAL.md`](PROPOSAL.md), [`RELATED_WORK.md`](RELATED_WORK.md),
[`COURSE_RUBRIC_MAP.md`](COURSE_RUBRIC_MAP.md); lifecycle audit log: `make lifecycle`.

## 5q. Amendment 18: label-free adaptation, gated and ungated (pre-registered)

Declared in [`AMENDMENT_18.md`](AMENDMENT_18.md) (commit 11bc658), with the label-free gate setting chosen
on practice seeds 100–102, before any run on seeds 2000–2009. Family R: five per-seed tests, Wilcoxon,
two-sided, Holm.

Result, stated plainly. Amendment 18 tested label-free adaptation, the alternative to buying evidence: self-training on the
deployed model's own confident predictions (88% of them right). Over 240 units (fresh seeds
2000–2009, DINOv2, CLIP and SigLIP, eight shifts) it was harmful in 46.7% of them, lowered defect
recall from 0.719 to 0.591 and pushed shifted balanced accuracy below no update in 9 of 10 seeds.
Gating the same label-free candidates on 120 verified images cut harmful updates to 2.5%, and the
verified refit through ShiftGuard's gate cost 160.8 less per seed than no update; all five declared
predictions held (Holm p = 0.010). Against us, the same verified refit without the gate was cheaper
still, so the gate earns its labels on label-free, contaminated or faulty candidates, not on clean
verified ones.

Full tables: [`RESULTS_AMENDMENT_18.md`](RESULTS_AMENDMENT_18.md).

## 5r. Amendment 19: a risk-tiered gate (pre-registered)

Declared in [`AMENDMENT_19.md`](AMENDMENT_19.md) (commit 8cebfc2), with tau = 0.20 chosen on practice
seeds 100–102, before any run on seeds 2100–2109. Family S: three per-seed tests, Wilcoxon, two-sided,
Holm.

Result, stated plainly. Amendment 19 answered that result: a risk-tiered gate deploys a candidate trained on verified labels
directly when the cross-validated noise estimate of its own labels is at most 0.20 (chosen on practice
seeds), and sends mislabelled and label-free candidates through the full gate. Over 720 units (fresh
seeds 2100–2109, three backbones, eight shifts; clean, 25%-mislabelled and label-free candidates) it cost
42.1 less per seed than gating every candidate and 104.4 less than gating none, with 3.1% harmful updates
against 44.2% ungated; all three declared predictions held in 10 of 10 seeds (Holm p = 0.006). Against
us: 0.6 points more harmful updates than gating every candidate (3.1% against 2.5%), and gating a
mislabelled candidate cost more than not updating at all (470.7 against 438.7).

Full tables: [`RESULTS_AMENDMENT_19.md`](RESULTS_AMENDMENT_19.md).

## 5s. Amendment 20: a three-tier gate, on simulated and real shifts (pre-registered)

Declared in [`AMENDMENT_20.md`](AMENDMENT_20.md) (commit 01971c2), with r = 0.25 chosen on VisA practice
seeds 100–102, before any run on seeds 2200–2209. A code check on MVTec AD 2 practice seeds changed the
declared real-shift comparisons, which the declaration discloses. Family T: four per-seed tests,
Wilcoxon, two-sided, Holm.

Result, stated plainly. Amendment 20 added a third tier: a verified candidate whose labels' noise estimate is at least 0.25
(chosen on practice seeds) is refused without buying gate labels. On fresh seeds 2200–2209 it saved 4.0
per seed against the tiered gate on simulated VisA shifts and 6.8 on real shifts (MVTec AD 2 lighting,
M2AD views and illuminations, Real-IAD camera positions), and on real shifts it cut harmful updates from
20.8% (deploying every candidate) to 1.7%; all four declared predictions held in 10 of 10 seeds (Holm p =
0.008). Against us: on real shifts no policy raised shifted balanced accuracy, not updating was cheaper
than any update (596.5 against 613.6), and the noise estimate, which reads hard data as noisy, refused
95% of correctly labelled candidates; the tiered gate never used its direct tier there.

Full tables: [`RESULTS_AMENDMENT_20.md`](RESULTS_AMENDMENT_20.md).

## 5t. Amendment 21: label budgets on real shifts and a calibrated label-noise check (pre-registered)

Declared in [`AMENDMENT_21.md`](AMENDMENT_21.md) (commit 7216656) before any run on seeds 2300–2309. The
calibrated check was designed on practice seeds after the absolute check failed there; its threshold is
the frozen 0.1. Family U: five per-seed tests, Wilcoxon, two-sided, Holm.

Result, stated plainly. Amendment 21 found why the gate blocked every real-shift update: its label-noise check read hard data as
wrong labels (correct labels scored 0.32 under real shifts, against a 0.1 limit). Checking instead the
excess over the same estimate on the gate's own 120 verified holdout labels needs no new labels or
thresholds. On fresh seeds 2300–2309 it cost 28.4 less per seed than the absolute check on VisA, still
stopped every mislabelled VisA candidate that the gate without a noise check let through (10.4%), and on
M2AD and Real-IAD let correctly labelled updates through: shifted balanced accuracy +0.021 with 4,000
labels, with no harmful update against 12.2% when deploying every candidate; all five declared
predictions held in 10 of 10 seeds (Holm p = 0.010). Against us: on real shifts the labels paid back only
after about 15,000 later items, beyond the declared 1,600-item horizon, so not updating stayed cheapest
there; the calibrated check cannot tell correct from mislabelled labels on real shifts; and on VisA
Amendment 20's three-tier gate was cheaper still (386.3 against 402.4).

Full tables: [`RESULTS_AMENDMENT_21.md`](RESULTS_AMENDMENT_21.md).

## 5u. Amendment 22: a unified gate (pre-registered; not supported)

Declared in [`AMENDMENT_22.md`](AMENDMENT_22.md) (commit cc7de63), with the reference model and both
thresholds chosen on practice seeds, before any run on seeds 2400–2409. Family V: four per-seed tests,
Wilcoxon, two-sided, Holm.

Result, stated plainly. Amendment 22 tried to combine the two: predict the calibrated check's reference from signals that need no
new labels (the deployed model's uncertainty on shifted and clean images, and the noise estimate on its
clean calibration labels), then deploy, refuse or gate on the predicted excess. On fresh seeds 2400–2409
it cost 14.8 less per seed than the calibrated gate on VisA and 6.1 less on real shifts (Holm p = 0.008),
but it was not clearly cheaper than the three-tier gate on real shifts (−2.0 per seed, 4 of 10 seeds
higher, Holm p = 0.322), so the declared hypothesis was not supported. Also against us: on VisA it
equalled the three-tier gate, on real shifts it made one harmful update (1.1%) by sending mislabelled
candidates straight to deployment, and not updating stayed cheapest there (573.8 against 589.2).

Full tables: [`RESULTS_AMENDMENT_22.md`](RESULTS_AMENDMENT_22.md).

## 5v. Amendment 23: a gate with a stated error rate (pre-registered)

Declared in [`AMENDMENT_23.md`](AMENDMENT_23.md) (commit 45c4025), with alpha fixed in advance and the
bound chosen on practice seeds by a rule fixed in advance, before any run on seeds 2500–2509. A point
prediction (the error rate) and family W (two per-seed tests, Wilcoxon, two-sided, Holm).

Result, stated plainly. Amendment 23 gave the gate a stated error rate: promote only if the golden-set check passes and the 5%
quantile of the candidate's balanced-accuracy gain over 2,000 paired bootstrap resamples of the 120
verified holdout images is above zero (alpha = 0.05, fixed before any run; no label-noise estimate or
tuned threshold). On fresh seeds 2500–2509 it promoted 18 of the 402 candidates that did not improve
shifted test balanced accuracy (4.5%, 95% upper bound 6.6%), below the declared 5% on average though the bound does not exclude higher rates, and both declared
tests held (Holm p = 0.004). Against us: the upper bound does not exclude a rate above 5%; the tuned gate
promoted a similar share (4.7%) and was cheaper on VisA (429.0 against 437.9) with fewer harmful updates
(1.2% against 2.1%); and the exact-bound variant almost never promoted, costing more than not updating
(471.6 against 447.7).

Full tables: [`RESULTS_AMENDMENT_23.md`](RESULTS_AMENDMENT_23.md).

## 5w. Amendment 24: the certified gate inside the streaming controller (pre-registered)

Declared in [`AMENDMENT_24.md`](AMENDMENT_24.md) (commit 18ae791), designed on practice seeds 100–102 only, before any run on seeds 2600–2609. Family X (three per-seed tests, Wilcoxon, two-sided, Holm).

Result, stated plainly. Amendment 24 put the certified rule into the full streaming controller as an option (the default is unchanged) and ran every Amendment 8 scenario on fresh seeds 2600–2609 (eight parts, 7,040 policy runs). All three declared tests held (Holm p ≤ 0.016): the certified rule cut harmful updates per run from 0.099 to 0.047 for retraining on alarm through a gate, and from 0.017 to 0.006 for ShiftGuard (retraining on every alarm without a gate made 0.531), at about the same cost (69.3 against 69.2 per run for ShiftGuard). Against us: never retraining with the review rule stayed cheapest (68.6 per run), and the certified rule blocked more candidates (0.21 against 0.12 per run), some of which would have helped.

Full tables: [`RESULTS_AMENDMENT_24.md`](RESULTS_AMENDMENT_24.md).

## 5x. Amendment 25: testing the 5% target (pre-registered)

Declared in [`AMENDMENT_25.md`](AMENDMENT_25.md) (commit 4b708e7), with the nominal level fixed in advance and the test chosen on practice seeds 100–102, before any run on seeds 2700–2719. A point prediction (the 95% upper bound below 5%) and family W (two per-seed tests, Wilcoxon, two-sided, Holm).

Result, stated plainly. Amendment 25 set out to bound the false-promotion rate below 5% rather than meet it on average: the same gate at a nominal level of 0.025, using a paired, class-balanced sign-flip test chosen on practice seeds, on 20 fresh seeds 2700–2719 (1,620 units). It promoted 20 of the 760 candidates that did not improve shifted test balanced accuracy (2.6%, 95% upper bound 3.8%), so the declared bound below 5% held, and both declared tests held (Holm p < 0.001). Against us: on VisA it was barely cheaper than not updating (462.4 against 464.4) and dearer than the tuned gate (445.4) and the three-tier gate (396.0); on real shifts it approved almost nothing and not updating stayed cheapest (571.2 against 596.6); and the bootstrap bound at the same level would have missed the claim (4.3%, upper bound 5.8%).

Full tables: [`RESULTS_AMENDMENT_25.md`](RESULTS_AMENDMENT_25.md).

## 5y. Amendment 26: a real ten-year stream, CLEAR-10 (pre-registered; not supported)

Declared in [`AMENDMENT_26.md`](AMENDMENT_26.md) (commit 53d5565), designed on three practice classes and seeds 100–102 only, before any run on the seven other classes and seeds 2800–2809. Family Y (four per-seed tests, Wilcoxon, two-sided, Holm).

Result, stated plainly. Amendment 26 ran ShiftGuard on a real ten-year stream: CLEAR-10, Flickr photos of 11 everyday object classes uploaded from 2004 to 2014 (everyday photos, not an inspection line), each class against the rest, through nine periods, on seven classes unseen in design and fresh seeds 2800–2809. Three of the four declared tests held (Holm p = 0.008): with a small first labelled set the gate raised balanced accuracy over not updating (0.958 against 0.949), and with 25% wrong labels it blocked every harmful update that updating every period made (0 against 2.84 and 2.86 per stream). The fourth failed: the gate was not clearly more accurate than updating every period (0.9579 against 0.9572, Holm p = 0.105), so the declared hypothesis was not supported. Against us: not updating was cheapest in every condition (for example 285.4 against 535.4 for the gate with the full start), because the frozen model barely drifted over ten years and the labels cost more than the errors they saved; and the gate still made 0.83 harmful updates per stream with the small start, against 1.10 for updating every period.

Full tables: [`RESULTS_AMENDMENT_26.md`](RESULTS_AMENDMENT_26.md).

## 5z. Amendment 27: on CLEAR-10, update only when the drift test fires (pre-registered)

Declared in [`AMENDMENT_27.md`](AMENDMENT_27.md) (commit 289aaac), designed on three practice classes and seeds 100–102 only, before any run on the seven other classes and seeds 2900–2909. Family Z (four per-seed tests, Wilcoxon, two-sided, Holm).

Result, stated plainly. Amendment 27 kept Amendment 26's CLEAR-10 stream and bought labels only when the frozen nearest-neighbour drift test (Amendment 6) fired on 100 unlabelled photos of the new period, then gated the candidate. On seven unseen classes and fresh seeds 2900–2909 the test fired in 4% to 8% of periods, and all four declared tests held (Holm p = 0.008): against scheduled retraining it cost 680.6 less per stream than updating every period and 242.4 less than gating every period, made fewer harmful updates, and with wrong labels it made none, while the same trigger without the gate made 0.27 to 0.43 per stream. Against us: not updating stayed cheapest in every condition, by 3.9% to 5.3% (for example 274.7 against 261.2 with the full start), and with the small start gating every period was more accurate (0.954 against 0.944).

Full tables: [`RESULTS_AMENDMENT_27.md`](RESULTS_AMENDMENT_27.md).

## 5za. Amendment 28: the same test with CLIP features (pre-registered)

Declared in [`AMENDMENT_28.md`](AMENDMENT_28.md) (commit ad691b7), designed on three practice classes and seeds 100–102 only, before any run on the seven other classes and seeds 3000–3009. Family ZB (Amendment 27's four tests).

Result, stated plainly. Amendment 28 repeated Amendment 27 with frozen CLIP ViT-B/16 features in place of DINOv2, with nothing retuned, on the seven unseen classes and fresh seeds 3000–3009. The drift test fired more often (18% to 28% of periods), and all four declared tests held again (Holm p = 0.008): ShiftGuard cost 603.8 less per stream than updating every period and 193.1 less than gating every period, made fewer harmful updates, and with wrong labels made none, while the same trigger without the gate made 0.97 to 1.00 per stream. Against us: not updating was cheaper still, by a wider margin than with DINOv2 (1.2 to 1.7 times; for example 183.8 against 109.5 with the full start), because the drift test fires more often on CLIP features and the labels it then buys are not repaid.

Full tables: [`RESULTS_AMENDMENT_28.md`](RESULTS_AMENDMENT_28.md).

## 5zb. Amendment 29: buy labels only when the predicted saving covers their price (pre-registered)

Declared in [`AMENDMENT_29.md`](AMENDMENT_29.md) (commit 2667214), designed on three practice classes and seeds 100–102 only, before any run on the seven other classes and seeds 3100–3109. A point prediction (within 1% of not updating) and family ZC (two per-seed tests, Wilcoxon, two-sided, Holm).

Result, stated plainly. Amendment 29 added a price check to Amendment 27's rule: when the drift test fires, a label-free estimate of the rise in errors (average thresholded confidence on 500 unlabelled images) must cover the labels' declared price over one period (a rise of 0.02), a threshold set by the declared prices. On the seven unseen CLEAR-10 classes and fresh seeds 3100–3109 it bought labels in 9 of the 159 periods where the drift test fired, cost within 1% of not updating (313.99 against 313.19 per stream, ratio 1.0025), and both declared tests held (Holm p = 0.004): it cost 17.8 less per stream than Amendment 27's rule and 698.9 less than updating every period. Against us: it was still not cheaper than not updating, it made no model more accurate, and on this stream it reduces to almost never updating; whether it buys labels when a change does raise errors is not tested here, and label-free signals missed heavy blur in Amendment 10.

Full tables: [`RESULTS_AMENDMENT_29.md`](RESULTS_AMENDMENT_29.md).

## 5zc. Amendment 30: the same rules on a second real stream, camera traps 2008–2013 (pre-registered)

Declared in [`AMENDMENT_30.md`](AMENDMENT_30.md) (commit 6350a8e), designed on three practice labels and seeds 100–102 only, before any run on the seven other labels and seeds 3200–3209. A point prediction (within 1% of not updating) and family ZD (four per-seed tests, Wilcoxon, two-sided, Holm).

Result, stated plainly. Amendment 30 repeated Amendments 27 to 29 on a second real, long-running stream: WCS camera traps (the collection the iWildCam benchmarks are drawn from; LILA BC, CDLA-Permissive), ten labels present in every year from 2008 to 2013, one period per year, 25,173 photos embedded with frozen DINOv2 (FMoW-Time was planned first and dropped, unused, after its download was cut four times). Here errors do rise: new camera sites come online every year and the price-checked rule bought labels in 279 of 1,119 periods where the drift test fired. On seven unseen labels and fresh seeds 3200–3209 the declared hypothesis was not supported. Three tests held (Holm p = 0.008): it cost 1,002.6 less per stream than updating every period and 108.6 less than Amendment 27's rule, and made 2.1 fewer harmful updates under wrong labels. With a full start and clean labels it was the cheapest policy (721.0 against 745.0 for not updating), but that edge was not significant (7 of 10 seeds, Holm p = 0.105), and over all conditions it cost 2.3% more than not updating (790.7 against 773.2), so the point prediction failed. Camera-trap photos are not an inspection line.

Full tables: [`RESULTS_AMENDMENT_30.md`](RESULTS_AMENDMENT_30.md).

## 6. Reproduction on Colab (run by the student, not an independent party)

The student ran `notebooks/colab_reproduction.ipynb` on a Colab Tesla T4 (torch 2.14.1+cu130,
scikit-learn 1.10.0, numpy 2.4.6, repository commit 3be5bcf) and returned the executed notebook,
committed unchanged as `notebooks/colab_reproduction_executed.ipynb` (checked for tokens and
personal details first; none found). The report stage reads its outputs into `docs/RESULTS.md`.

- Leakage audit repeated on Colab: passed.
- Both released feature files matched their SHA-256 pins.
- DINOv2 re-extracted on the GPU at the pinned commit (7764ea0) for 200 images under each of the
  9 variants: minimum cosine similarity 1.0 for every variant, largest absolute difference
  0.000095. Verdict printed by the notebook: REPRODUCED.
- Full `dvc repro` on Colab: all 6 pre-registered differences equal the committed values
  (-5.20, -26.60, -61.00, -5.60, -3.10, -247.00).

Scope of that check: 1,800 of the 42,381 DINOv2 embeddings were re-extracted on a GPU; ResNet18
was checked by checksum only.

## 7. Supporting evidence (exploratory)

- **Offline, clean test split (E1 to E4, calibrated):** AUROC 0.845 handcrafted, 0.905 ResNet18,
  0.957 DINOv2; ECE after calibration 0.026, 0.024, 0.018. Under heavy blur DINOv2 keeps AUROC
  0.810 against 0.605 for ResNet18. Under JPEG quality 10 every backbone is weak (DINOv2 AUROC
  0.741).
- **Label-quality rule on the new seeds:** with 50% flipped labels, drift_only makes 179.1
  errors and 2.80 harmful updates, ShiftGuard 74.9 and 0.20, static 61.4 and 0.
- **Ablations over the suite:** removing abstention costs +219.2 errors (p 0.002); removing the
  gate adds +0.8 harmful updates (p 0.016); removing rollback, the investigate step or the label
  check shows no clear difference on these seeds.
- **Evidently cross-check:** Evidently and the controller agree on every window (1.00), which is
  by construction (same KS rule), so it checks the implementation, not the rule. Dimmer lighting
  is never flagged; blur and heavy blur always are.
- **Release gate (CI):** the shipped model (initial champion of seed 300, golden-gate half of
  validation, Amendment 1): AUROC 0.975, balanced accuracy 0.901, recall 0.857, ECE 0.031: AUROC, balanced accuracy and
  recall above their floors (0.85, 0.75, 0.80) and ECE below its ceiling (0.15). The Amendment 1 registry replay's model (seed 400) failed
  the recall floor (0.762) and was not shipped; see [`RELEASE.md`](RELEASE.md).
- **Amendment 8, dearer review (added after the first M2AD jobs finished):** with a review priced
  at 0.3 instead of 0.1 (Chow threshold 0.3), `sg_chow` cost 13.3% to 41.2% less than never updating
  on VisA (DINOv2), MVTec AD 2, Real-IAD and M2AD camera; it reviewed 55.3% of M2AD items (177.5
  per run against 209.8 for reviewing everything); and never updating with the same rule beat the
  controller by 82.1, 23.1 and 21.1 per seed on the first three (0/10 seeds lower) and tied on M2AD.
- **Latency (GitHub Actions, 2 cores, batch 1, pretrained weights):** DINOv2-S/14 107.0 ms per
  image, head and decision 0.23 ms.

## 8. Limitations, stated plainly

- **For the original controller, never updating is cheaper once labels are priced.** Amendment 1: ShiftGuard minus static
  +150.0 per seed (Holm p 0.018), on MVTec AD 2 +43.5 (Holm p 0.006); unc_review is cheaper still.
  sg_budget closes most of the gap but still costs +38.7 more than static.
- **Amendment 2: the fix halves the gap but does not close it with DINOv2.** sg_patience − static
  +60.9 per seed (Holm p 0.012); break-even label price about 0.014 of one decision error. With
  CLIP the same comparison is inconclusive (+25.5, Holm p 0.25), so the cost conclusion depends on
  the backbone. 
- **Amendment 3: the review-based fix wins on cost, with limits.** `sg_review` beats static on
  fresh seeds with all three backbones and on MVTec AD 2, but it was designed after seeing earlier
  results, its gain with DINOv2 and on MVTec AD 2 comes from widened review, it depends on the
  review price, and on KSDD2 it was inconclusive in Amendment 4 (significant in Amendment 6). Three backbones, one head type.
- **No production stream.** Shifts on VisA and KSDD2 are simulated; MVTec AD 2's lighting,
  Real-IAD's camera positions and M2AD's views and lightings are the real shifts. No months-long stream with real label costs is
  public.
- **The controller depends on its drift trigger.** On Real-IAD the camera change lowered accuracy
  by about five points but the frozen drift trigger rarely fired, so the controller had nothing to
  guard and its safety claim was not tested there. Amendment 6's nearest-neighbour test, chosen on
  VisA tuning seeds without re-tuning anything on Real-IAD, catches that change (94.8% of
  post-change checks). It was designed after seeing the failure, so Amendment 7 froze it and
  tested it on M2AD, which played no part in its design; it caught a camera change and a lighting
  change there on every seed with no false alarms. Slow and partial changes (Amendment 8) are
  flagged less often (18.1% to 82.5% of checks) and are mixtures, not recorded slow drift. Retraining did not repair the camera change for any policy.
- **Amendment 8's large saving is a classic rule's.** Chow's reject rule with a threshold set by the
  declared prices cut cost by 34.3% to 63.0% everywhere, with or without the controller; on KSDD2
  the controller cost more than the rule alone. On weak heads the rule nears reviewing everything,
  and it relies on calibrated probabilities. Amendment 9's retraining on reviewed items cost 52.7 to
  266.3 less per seed than scheduled retraining but beat the rule alone only under strong shifts
  (significantly only on KSDD2); it assumes reviewers' labels are free and correct. Over a
  three-times-longer deployment (Amendment 10) cost-triggered retraining beat the rule by 2.1% to
  13.0% on VisA and KSDD2 but cost 2.4% more on MVTec AD 2, and the rule that buys no labels was
  cheaper than every policy that buys them.
- **Seeds re-split the same images.** Each seed draws new streams from the same 4,709 VisA images,
  so seeds are not independent datasets (the same holds for MVTec AD 2 and KSDD2); with 10 seeds the
  smallest exact p is 0.002.
- **LOCO could not confirm anything:** six categories give a smallest Holm p of 0.094, a design
  error in the amendment.
- **The release rule is post hoc.** It was added after the seed-400 registry model failed the
  release gate ([`RELEASE.md`](RELEASE.md)); it changes only the packaged model, not any result.
- **v1: small or no gain over never updating.** Error difference against static is inconclusive
  (Holm p 0.102) and total cost is essentially equal (-3.1, interval -36.0 to +38.8). On the six
  main scenarios static makes fewer errors (exploratory, +15.3 for ShiftGuard). The demonstrated
  value is safe updating, not better accuracy.
- **Heavy blur and the new families favour drift_only on errors.** Heavy blur: 88.3 for
  ShiftGuard vs 77.1 for drift_only (+11.2, interval -1.3 to +25.1, not significant). Over the
  three new families ShiftGuard makes +34.0 more errors than drift_only (p 0.018, exploratory),
  while making 1.4 fewer harmful updates.
- **Safety costs labels:** 4,254 verified labels per seed vs 2,990 (+42%).
- **Simulated labels and faults.** Verified labels are replayed VisA ground truth with a two-batch
  delay; contamination and the faulty deployment are injected. Rollback removed the faulty model
  in 2 of the 3 seeds where it was promoted (seeds 303 and 308; not 306).
- **Mostly synthetic shifts**, ten seeds per stage; intervals are wide. Streams sample with
  replacement.
- **CPU latency only for pretrained weights:** 107 ms per image on a 2-core runner; no GPU serving
  benchmark.
- **The release gate is a regression guard**, measured on the validation split the threshold was
  fitted on, not an estimate of accuracy.
- **Development history:** seeds 0 to 4 and 200 to 204 and the six main scenarios were seen while
  building the system, and the label rule and gate fix were designed after seeing the contaminated
  scenario. That is why only the pre-registered run on new seeds and new shift families counts as
  evidence.
- **The registry demos (seed 300 in v1, seed 400 in Amendment 1) show one version only,** because ShiftGuard did not promote on
  that seed; promotion and rollback in the registry are covered by `tests/test_registry.py`.

## 9. Reproduction checklist

Python 3.13 on Linux. About 2 GB of disk for VisA. The repository and the feature release are
public, so no token is needed. The project zip has no `.git` folder; clone the public repository
for the history, the pre-registration commits and the `features` branch.

| Step | Command | Expected output |
|---|---|---|
| 1 | `git clone` the repository and `cd shiftguard-fm` | Working tree at the latest commit |
| 2 | `python3.13 -m venv .venv && source .venv/bin/activate` | A fresh environment |
| 3 | `pip install -r requirements.lock -r requirements-torch.txt && pip install -e . --no-deps` | Pinned packages installed |
| 4 | `make lint` | `All checks passed!` and no file to reformat |
| 5 | `pytest -q` | All tests pass |
| 6 | `make gate` | JSON with `"passed": true`, AUROC 0.975, balanced accuracy 0.901 |
| 7 | `dvc repro` | VisA downloaded; `4709 images, defects=600, audit passed=True`; both feature files "match the pin"; ends with `wrote docs/RESULTS.md` |
| 8 | `git status --short results docs/RESULTS.md` | Nothing changed: the run gives the committed numbers |
| 9 | `python -c "import json; print(json.load(open('results/v1/confirmatory.json'))['primary'])"` | `mean_diff` -5.2, `ci95_low` -6.2, `ci95_high` -4.2, `p_value` 0.00195 |
| 10 | `docker build -t shiftguard-fm .`, `docker run -d -p 8000:8000 shiftguard-fm`, then `python scripts/smoke_predict.py http://localhost:8000` (as in `ci.yml`) | `/predict on a real image: defect p=0.9185; published features give p=0.9185` |
| 11 | Open `notebooks/colab_reproduction.ipynb` in Colab with a GPU and run all (no secret needed) | `REPRODUCED`, and six lines of "here X, committed X" with equal values |
| 12 | `make mlflow`, `make serve`, `make console` | MLflow UI, API on port 8000, console on port 8501 |
| 13 | `make verify` | `analyses reproduce from the committed runs` and `N claims checked, 0 problem(s)` |

CI does steps 4, 5, 6, 13, the DVC graph check and step 10 on every push; the latest run on the
default branch is green.

## 10. Where each claim lives

| Claim | File |
|---|---|
| Pre-registered protocol and its timestamp | `docs/PREREGISTRATION.md`, commit 5348459 |
| v1 confirmatory numbers | `results/v1/confirmatory.json`, `docs/RESULTS.md` (generated by `src/shiftguard/report.py`) |
| Amendment 1 protocol and its timestamp | `docs/AMENDMENT_1.md`, commit f8373aa |
| Amendment 1 confirmatory, LOCO and external numbers | `results/amendment1/analysis.json` (from `src/shiftguard/analysis.py`), runs in `results/stream`, `results/loco`, `results/external` with `provenance.json` |
| Where the extra cost comes from (exploratory) | `results/diagnostics/diagnostics.json`, `scripts/diagnostics.py` |
| Which model ships and why | `results/release.json`, `docs/RELEASE.md` |
| Per-scenario and ablation tables | `results/stream/stream_summary.csv`, per seed in `results/stream/stream_runs.csv` |
| Paired test and Holm correction | `src/shiftguard/stats.py`, `tests/test_stats.py` |
| Frozen thresholds and tuning grid | `results/tuning/selected.json`, `results/tuning/grid.csv` |
| Leakage audit | `results/leakage_audit.json`, `src/shiftguard/data.py` |
| Offline backbone results | `results/offline_summary.csv` |
| Label-rule check | `results/check/check_summary.csv` |
| Registry replay and snapshot | `results/registry_log.json`, `results/registry_snapshot.json` |
| Evidently cross-check | `results/monitoring_summary.json` |
| Latency | `results/latency_runner.json` |
| Feature provenance and pins | `params.yaml` (`features:`), release `features-v2` with `SHA256SUMS` and `provenance.json` |
| Colab reproduction | `notebooks/colab_reproduction_executed.ipynb` |
| Controller rules and gate | `src/shiftguard/controller.py`, `tests/test_controller.py` |
| Stream simulation and scenarios | `src/shiftguard/simulate.py`, `tests/test_simulate.py` |
| Screenshots of the running services | `docs/images/`, README "Demo" |
| Amendments 2–7 protocols and timestamps | `docs/AMENDMENT_2.md` (5bba72d), `docs/AMENDMENT_3.md` (4e4c264), `docs/AMENDMENT_4.md` (b8e7923), `docs/AMENDMENT_5.md` (c78365d), `docs/AMENDMENT_6.md` (d779207), `docs/AMENDMENT_7.md` (c5e2d14) |
| Amendments 3–5 numbers | `results/amendment3/analysis.json`, `results/amendment3/posthoc.json`, `results/amendment4/analysis.json`, `results/amendment5/analysis.json`, `results/amendment6/analysis.json`, `results/amendment7/analysis.json`; runs and per-job provenance in `results/amendment3/*/`, `results/amendment4/ksdd2/`, `results/amendment5/realiad/`, `results/amendment6/*/`, `results/amendment7/*/` (M2AD: aggregates and per-job provenance only) |
| Every headline number in the paper and reports | `docs/claims.yaml`, checked by `make verify` (`scripts/verify_all.sh`, `scripts/verify_claims.py`) in CI |
| Reviewer objections and their status | `docs/REVIEWER_OBJECTIONS.md` |

## 11. AI assistance and who did what

This project was built with substantial AI help, and an evaluator should weigh it that way.

- **Topic and specification:** the student chose the topic. The first specification came from a
  conversation with a general-purpose AI chat assistant that the student pasted in; the coding
  assistant suggested changes (a fixed decision table, labels from held-out VisA replay, fewer
  categories).
- **Code, tests, workflows, documentation and analysis:** written by an AI coding assistant in the
  student's workspace, at the student's request and direction. Commits carry a `Co-Authored-By`
  line naming the assistant.
- **Reviews:** the student obtained two strict AI reviews (scored 6.5 and 7.9 of 10). Every
  finding was addressed; the pre-registration, new seeds, paired statistics and static baseline
  came from those reviews.
- **Reproduction:** the student (not an independent party) ran the Colab notebook on a T4 GPU and returned the
  executed copy.
- **Not done by any AI:** submitting the course registration and any declaration of authorship
  are the student's.

## 12. Rules followed throughout

- No number in the README, report or this document was typed by hand from memory; the tables in
  `docs/RESULTS.md` are generated from the result files.
- Unfavourable results are reported next to favourable ones, and exploratory results are labelled
  as such.
- After the confirmatory run, no seed, scenario, metric or threshold was changed.
