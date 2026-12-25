# ShiftGuard-FM: Safe Model Updating for Foundation-Model Visual Inspection under Distribution Shift

Short project report.

## 1. Problem

A visual inspection model built on frozen foundation-model embeddings is cheap to train, but in
production the camera, the lighting, the defect rate and the label feed all change. A drift
monitor can tell *that* something changed. It cannot tell whether retraining will help. Retraining
on every alarm wastes effort on harmless changes and can ship a worse model when feedback labels
are wrong or the new model is deployed with a bug. ShiftGuard-FM asks: **given the signals a real
plant can see, which action should the MLOps system take, and can updates be made safe?**

## 2. System

- **Model.** Frozen backbone → 768-d embedding (DINOv2-S/14: CLS token + mean patch token) →
  scikit-learn head (StandardScaler, PCA-128, class-balanced logistic regression) → Platt
  calibration → threshold chosen on validation (Youden) → a review band holding the 10% least
  certain validation parts. Output: accept, reject or send to review. Every candidate model in the
  replay goes through the same recipe, so calibration is applied everywhere.
- **Signals.** K-S drift on 20 embedding PCA components (Evidently's rule), review-rate rise,
  balanced accuracy on delayed verified labels with a Wilson bound, verified defect rate, and a
  post-promotion watch comparing the new and previous champion on the same verified images.
- **Controller.** A fixed six-rule decision table (rollback, alert on unreliable labels, retrain
  candidate, alert on defect-rate change, investigate, continue), a promotion gate (golden-set
  non-regression, gain on a 40% holdout of recent verified images, grouped by image, and a
  cross-validated label-noise check on the recent feedback) and a cooldown. Three thresholds
  (`perf_drop`, `min_gain`, `max_feedback_noise`) are chosen on a separate tuning set and frozen.
- **MLOps.** DVC pipeline (`prepare → fetch_features → features → train → tune → check → stream →
  registry → monitor → report`), MLflow tracking for every run and a Model Registry with `champion`
  and `previous` aliases (exported as `results/registry_snapshot.json`), Evidently drift reports,
  FastAPI service, Streamlit console, Docker Compose, and GitHub Actions running lint, format
  check, 40 tests, a release gate on validation data, an MLflow registry integration test, and a
  Docker smoke test that sends a real image to `/predict`.

## 3. Data and protocol

Six VisA categories: pcb1, cashew, candle, chewinggum, fryum and capsules (4,709 images, 600
defective). `pipe_fryum` was planned but failed the leakage audit (384 of its 600 images chain into
one near-duplicate group) and was replaced by `capsules` before any model was trained. For each
seed the images are split 40/15/15/30 into train, validation, test and stream, stratified by
category and label, with every near-duplicate group kept whole in one split. The leakage audit
found no exact or near duplicates across splits for any of the 13 seeds used (10 confirmatory, 3
tuning). Shifts are applied after splitting, deterministically per image: dimmer lighting, defocus
blur (sigma 1), sensor noise, heavy blur (sigma 2.5), and three new families described below.

Production is simulated by replaying 24 batches of 25 stream images; the change starts at batch 8.
Half of each batch receives a verified label two batches later (VisA ground truth replayed in place
of a real QA station); ShiftGuard's INVESTIGATE action requests extra labels, and every label is
counted. Scoring uses the separate test split under each batch's conditions and is never visible
to any policy. Every policy sees exactly the same stream.

**Tuning.** The `tune` stage tries 12 combinations of the three thresholds on tuning seeds 100–102
with a deliberately different stream (change at batch 6, 25% flipped labels, defect rate rising to
25%). The cost, fixed before tuning, is decision errors + 25 × harmful updates + 10 × unneeded
retrains over the six main scenarios. The cheapest setting (`perf_drop` 0.12, `max_feedback_noise`
0.15, `min_gain` 0.0; tuning cost 322.0, tied with `min_gain` 0.02 and taken first in grid order)
was committed before the confirmatory run.

**Honest history.** Earlier development used seeds 0–4 and 200–204 and the six main scenarios; the
label-quality rule and the gate fix were designed after seeing the contaminated scenario. Those
seeds are no longer used for any reported number.

**Pre-registration** ([`PREREGISTRATION.md`](PREREGISTRATION.md), committed and pushed before the
run). Ten new seeds (300–309); three shift families no model or decision had seen
(`camera_shift`: rotation up to 10° and offset up to 12 px per image; `jpeg`: quality 10;
`lens_dirt`: the same eight dark spots on every image); a 10-scenario suite (six main, heavy blur,
three new families). Per seed, each metric is summed over the suite and compared between policies
on the same streams. **One primary comparison:** harmful updates, ShiftGuard minus drift-triggered
retraining. **Five key secondaries**, Holm-corrected as one family: decision errors against static
and against drift-only, unneeded retrains against drift-only, total cost against static and
against drift-only. Test: exact two-sided sign-flip permutation over the 10 seeds; interval: 95%
percentile bootstrap of the mean paired difference. A corrected p of 0.05 or more is reported as
inconclusive. Everything else is exploratory.

## 4. Results

Full tables: `docs/RESULTS.md` (generated from `results/`). Mean ± 95% t-interval over the 10
confirmatory seeds. DINOv2 and ResNet18 features were extracted by the `extract-features` GitHub
Actions workflow on CPU with the DINOv2 code pinned to one commit and its weights checked by
SHA-256, and published as the `features-v2` release with checksums.

**Offline (E1–E4), balanced accuracy on the test split.**

| Backbone | Clean | Lighting | Blur | Heavy blur | Noise | Camera shift | JPEG | Lens dirt |
|---|---|---|---|---|---|---|---|---|
| Handcrafted | 0.760 | 0.760 | 0.599 | 0.527 | 0.660 | 0.655 | 0.539 | 0.735 |
| ResNet18 (ImageNet) | 0.832 | 0.793 | 0.635 | 0.565 | 0.680 | 0.750 | 0.519 | 0.717 |
| DINOv2-S/14 | **0.884** | **0.882** | **0.836** | **0.723** | **0.723** | **0.817** | **0.639** | **0.752** |

DINOv2 has the best clean AUROC (0.957 ± 0.007, against 0.905 for ResNet18 and 0.845 for
handcrafted features) and the best balanced accuracy under every shift. Heavy blur, JPEG and lens
dirt hurt it most. Platt calibration cuts its calibration error on clean images from ECE 0.067 to
0.018.

**Confirmatory result (pre-registered, whole 10-scenario suite, per seed).**

| Comparison | Mean difference | 95% interval | Seeds lower / tied | p | Holm p | Verdict |
|---|---|---|---|---|---|---|
| **Primary:** harmful updates, ShiftGuard − drift-only | −5.20 | [−6.20, −4.20] | 10 / 0 | 0.002 | n/a | ShiftGuard better |
| Decision errors, ShiftGuard − static | −26.6 | [−45.5, −3.5] | 8 / 0 | 0.051 | 0.102 | inconclusive |
| Decision errors, ShiftGuard − drift-only | −61.0 | [−91.3, −29.7] | 8 / 0 | 0.008 | 0.031 | ShiftGuard better |
| Unneeded retrains, ShiftGuard − drift-only | −5.6 | [−7.4, −3.6] | 8 / 2 | 0.008 | 0.031 | ShiftGuard better |
| Total cost, ShiftGuard − static | −3.1 | [−36.0, +38.8] | 6 / 1 | 0.902 | 0.902 | inconclusive |
| Total cost, ShiftGuard − drift-only | −247.0 | [−268.3, −221.9] | 10 / 0 | 0.002 | 0.010 | ShiftGuard better |

Per-seed totals over the suite:

| Policy | Decision errors | Harmful updates | Unneeded retrains | Verified labels |
|---|---|---|---|---|
| Static model | 688.9 ± 96.9 | 0 | 0 | 2990 |
| Retrain on every drift alarm | 723.3 ± 79.5 | 5.70 | 6.70 | 2990 |
| ShiftGuard | 662.3 ± 83.2 | 0.50 | 1.10 | 4254 |

**Exploratory (uncorrected p, no claims).**

- *Six main scenarios:* the static model makes the fewest errors (323.8 vs 339.1 for ShiftGuard
  and 445.3 for drift-only); ShiftGuard minus static +15.3 errors (p 0.078).
- *Heavy blur:* static 100.4, drift-only 77.1 (0.70 harmful updates per run), ShiftGuard 88.3
  (none). ShiftGuard minus static −12.1 (better in 6 seeds, tied in 3; p 0.031); ShiftGuard minus
  drift-only +11.2 (p 0.154). The gate blocked 10 of ShiftGuard's 20 candidates.
- *New shift families together:* ShiftGuard minus static −29.8 errors (p 0.027), ShiftGuard minus
  drift-only +34.0 (p 0.018) with 1.4 fewer harmful updates. Most of the gain over static is lens
  dirt (static 138.8, ShiftGuard 107.4, drift-only 86.3). On camera shift ShiftGuard is close to
  static (62.7 vs 64.3); on JPEG no policy helps (static 61.6, drift-only 62.4, ShiftGuard 64.8).
- *Contaminated feedback (35% flipped):* ShiftGuard 68.4 errors, static 61.4, drift-only 147.2
  (1.90 harmful updates). ShiftGuard matched static in 6 of 10 seeds; one harmful candidate passed
  the gate in seeds 306 and 309 (in 309 rollback removed it: 83 errors, 152 without rollback).
- *Faulty deployment:* ShiftGuard promoted the faulty artifact in 3 of 10 seeds (drift-only in 10
  of 10). Rollback removed it in seeds 303 and 308; in 308 that saved 21 errors (109 vs 130); in
  306 it stayed.
- *Label-quality rule at 15% and 50% flipped labels:* ShiftGuard 67.0 and 74.9 errors (0.1 and 0.2
  harmful updates), static 61.4, drift-only 98.3 and 179.1 (1.5 and 2.8). Without the rule errors
  and harmful updates are the same, but unneeded retrains rise from 0.3 to 1.7 and 1.4.
- *Ablations (whole suite):* no gate −14.1 errors (p 0.16) but +0.8 harmful updates (p 0.016); no
  rollback +5.0 errors; no investigate step +16.6 errors (p 0.12) with 1,264 fewer verified labels;
  no abstention +219.2 errors (p 0.002); naive F1 trigger −8.6 errors, +0.5 harmful updates and
  +5.7 unneeded retrains; no label rule identical errors, +1.6 unneeded retrains.
- *Evidently vs the controller:* agreement 1.00 on every window, by construction (same test, same
  rule, same columns), so it checks the implementation, not the rule. Dimmer lighting moves 35% of
  PCA columns on the whole stream and 8% in a 100-image window, so it is never flagged; DINOv2
  keeps 0.882 balanced accuracy under it.

**Amendment 1 (pre-registered after two reviews, fresh seeds 400–409, labels priced).** Cost =
errors + 25 × harmful updates + 10 × unneeded retrains + 0.1 × each verified label + 0.1 × each
human review. Thresholds re-tuned on seeds 100–102 only and frozen before the runs.

| Comparison | Mean difference | 95% interval | Holm p | Verdict |
|---|---|---|---|---|
| **Primary:** harmful updates, ShiftGuard − drift-only | −6.1 | [−7.0, −5.4] | p 0.002 | ShiftGuard better |
| Cost, ShiftGuard − static | +150.0 | [+132.2, +167.2] | 0.018 | ShiftGuard worse |
| Cost, ShiftGuard − periodic (same labels) | −109.2 | [−150.3, −71.6] | 0.018 | ShiftGuard better |
| Cost, ShiftGuard − wider human review | +172.1 | [+152.9, +192.3] | 0.018 | ShiftGuard worse |
| Cost, sg_budget − static | +38.7 | [+28.9, +47.7] | 0.018 | sg_budget worse |
| Errors, ShiftGuard − static | −4.9 | [−15.2, +3.1] | 0.500 | inconclusive |

The other four secondaries are in `docs/RESULTS.md` (two inconclusive against label-matched
drift-plus-gate and shadow baselines; sg_budget cheaper than ShiftGuard by 111.3). With labels
free, ShiftGuard − static is +3.1 (p 0.69). On **MVTec AD 2** (real lighting changes, VisA
thresholds frozen) the same pattern holds: harmful updates −4.3 vs drift-only (Holm p 0.006), cost
+43.5 vs static (Holm p 0.006). The **leave-one-category-out** analysis showed fewer harmful
updates in 6 of 6 categories but cannot reach significance with six units (smallest Holm p 0.094).
*Exploratory:* about 147 of the 150 extra cost is investigation labels; the investigate rule fires
in 79–90% of post-change batches under persistent shifts, yet at most 0.7 models per run are
promoted (`scripts/diagnostics.py`).

## 5. What the results say

1. **The pre-registered primary claim holds.** ShiftGuard makes 5.2 fewer harmful updates per seed
   than retraining on every drift alarm (0.50 vs 5.70), in all 10 new seeds, and also fewer
   unneeded retrains, fewer errors and lower total cost than drift-only, all surviving Holm
   correction.
2. **In v1 the static model remains the baseline to beat, and ShiftGuard does not beat it** (point 7
   gives the later review-based fix that does). Over the
   suite ShiftGuard has 26.6 fewer errors on average, but the corrected test is inconclusive and
   total cost is the same (−3.1, p 0.90). On the six main scenarios static is ahead. The
   contribution is **safe updating**, not better accuracy than never updating.
3. **Where updating is needed, ShiftGuard is in between.** On heavy blur and lens dirt it improves
   on static (exploratory) while drift-only improves more, at the price of harmful updates. The
   gate trades accuracy for safety.
4. **Safety costs labels.** The investigate step asks for 42% more verified labels (4,254 vs
   2,990 per seed); removing it gave 16.6 more errors, a difference the data cannot confirm.
5. **Amendment 1 sharpens point 2.** Once labels are priced, never retraining is cheaper than
   ShiftGuard on both datasets, and widening human review is cheaper still. The safety result
   replicates; the cost result is against ShiftGuard.
6. **Amendment 2 tests a fix and a second backbone** (fresh seeds 600–609, full tables in
   [`RESULTS_AMENDMENT_2.md`](RESULTS_AMENDMENT_2.md)). A waiting period before re-investigating
   (sg_patience) cut the cost by 65 per seed with DINOv2 (10/10) and by 97.9 with CLIP (10/10),
   with the safety result intact. Never retraining stayed cheaper with DINOv2 (+60.9, Holm p 0.012);
   with CLIP the difference is inconclusive (+25.5, Holm p 0.25).
7. **Amendments 3 and 4 test a review-based fix, a third backbone, an established baseline and a
   new product** (fresh seeds, full tables in [`RESULTS_AMENDMENT_3.md`](RESULTS_AMENDMENT_3.md)
   and [`RESULTS_AMENDMENT_4.md`](RESULTS_AMENDMENT_4.md)). `sg_review`, whose investigate rule
   widens human review instead of buying labels, is cheaper than never retraining with DINOv2
   (−17.8 per seed, p 0.006), CLIP (−121.8), SigLIP (−107.3) and on MVTec AD 2 (−21.9; Holm p 0.016
   each), keeps the safety result, and costs 243.8 less than the Drift Detection Method. With DINOv2
   it ties widened review alone (Holm p 0.625) and on MVTec AD 2 widened review alone is cheaper, so
   there the gain is review, not retraining. On KSDD2 (a different product, thresholds frozen) the
   safety result replicates (−6.7, Holm p 0.008) and the cost gain is inconclusive (Holm p 0.21).
   **Amendment 5 tests a real camera change** (Real-IAD, 151,050 images of 30 products, camera
   positions 1–3 before the change and 4–5 after, thresholds frozen, seeds 900–909; tables in
   [`RESULTS_AMENDMENT_5.md`](RESULTS_AMENDMENT_5.md)). The change lowers never-update balanced
   accuracy from 0.749 to 0.694, but the frozen drift trigger rarely fires (1.5% of post-change
   batches), so almost nothing retrains and the safety tests are inconclusive (−0.2, Holm p 1.000).
   `sg_review` is slightly cheaper than never retraining (−3.6 per seed, 10/10, Holm p 0.008),
   from review alone (identical to widened review on every seed). **Amendment 6 adds a
   nearest-neighbour drift test** to the trigger, declared before its runs and chosen on VisA tuning
   seeds only (seeds 1000–1009, all four datasets; tables in
   [`RESULTS_AMENDMENT_6.md`](RESULTS_AMENDMENT_6.md)). It flags 94.8% of post-change checks on
   Real-IAD with 0.6% false alarms before the change; ShiftGuard then makes 1.0 fewer harmful updates
   per seed than drift-only retraining (10/10, Holm p 0.008), `sg_review` costs 35.4 less than never
   retraining (again equal to widened review alone), and all six tests on VisA, MVTec AD 2 and KSDD2
   hold, including KSDD2's cost saving (−80.5, Holm p 0.012). **Amendment 7 freezes that test**
   and checks it on M2AD (Cao et al., 2025), which played no part in its design, declared before any
   M2AD image was read (seeds 1100–1109; tables in [`RESULTS_AMENDMENT_7.md`](RESULTS_AMENDMENT_7.md)).
   It flags 94.4% of post-change checks after a camera change and 96.9% after a lighting change, with
   no false alarms (10/10 seeds each, Holm p 0.002); ShiftGuard again makes 1.0 fewer harmful updates
   per seed than drift-only retraining (Holm p 0.016), and `sg_review` costs 43.7 and 52.0 less than
   never retraining, again equal to widened review alone. **Amendment 8 adds slow and partial
   changes and cost-aware review** (fresh seeds 1200–1209, eight dataset and backbone combinations;
   tables in [`RESULTS_AMENDMENT_8.md`](RESULTS_AMENDMENT_8.md)). With Chow's reject rule, whose
   threshold is the review price over the error price (0.1), ShiftGuard cost 34.3% to 63.0% less
   than never retraining on all eight, 10/10 seeds each (Holm p 0.016), and under slow and partial
   changes made 1.4 to 3.2 fewer harmful updates per seed than retraining on every alarm wherever
   that did harm (Holm p ≤ 0.039). The saving belongs to the rule: never retraining with the same
   rule was not significantly more expensive anywhere and cheaper on KSDD2 (+22.4 for the
   controller, Holm p 0.016), and on M2AD the rule sends 94.2% of items to people, about the cost of
   reviewing everything. Amendment 9 tried to give retraining a cost role beyond the rule: candidates also learn from the
   items the rule sends to review (the reviewer's label, at no extra price), a new rule retrains
   when the projected cost would exceed the price of one retrain, and the gate compares costs under
   the rule instead of balanced accuracy. Declared before its runs (fresh seeds 1300–1309, same
   eight combinations), the result is mostly unfavourable. Over all changes, `sg_learn` was not
   cheaper than never retraining with the rule on any combination (mean per-seed differences −17.3
   to +23.2, all inconclusive). Under strong shifts (heavy blur, JPEG, lens dirt) it was 21.2
   cheaper per seed on KSDD2 (10/10 seeds, Holm p = 0.039) and cheaper on 8 or 9 of 10 seeds with
   each VisA backbone, not significant after correction (Holm p 0.064 to 0.195). It cost 52.7 to
   266.3 less per seed than retraining on a schedule with the same labels on all eight (10/10 seeds,
   Holm p = 0.039); harmful updates against retraining on every alarm were inconclusive (Holm p ≥
   0.156). With an unneeded retrain priced at zero (declared secondary analysis) it was cheaper than
   the rule with CLIP, SigLIP and on KSDD2 (uncorrected p ≤ 0.018), so its losses come from unneeded
   retrains. Descriptive: the verified labels bought for monitoring are unused by a never-retrain
   policy; without them the rule alone would cost 22.3 to 61.4 per run instead of 52.3 to 91.1. Amendment 10 asked whether retraining pays over a longer deployment. Every earlier stream gave a
   retrain at most 400 images to pay back; Amendment 10 used streams three times as long (72
   batches) and `sg_cost`, which retrains only on cost evidence, never on the accuracy alarm.
   Declared before its runs (fresh seeds 1400–1409, same eight combinations): `sg_cost` cost 2.1% to
   13.0% less than never retraining with the rule on VisA with all three backbones and on KSDD2 (8
   to 10 of 10 seeds, Holm p 0.016 to 0.039), and less under strong shifts on all four (Holm p ≤
   0.035); it made fewer unneeded retrains than `sg_learn` on seven of eight (Holm p ≤ 0.047).
   Against us: it cost 2.4% more on MVTec AD 2 (0/10 seeds lower, Holm p = 0.027) and was
   inconclusive on Real-IAD and M2AD, where retraining barely changed the decision errors. And the
   rule that buys no monitoring labels (`static_free`) was cheaper than every policy that buys them,
   by 32.7% to 53.5% against the rule with labels: the labels cost 90.0 to 90.4 per run, more than
   any retrain saved. Amendment 12 turned these results into a model an operator can check in advance. The cost
   difference between two policies is modelled as linear in the batches after the change, D(L) = a +
   b(L − 8): retraining beats the rule with labels beyond L* = 8 − a/b batches when b < 0, and can
   beat the rule without labels only if it saves more per batch than the labels it buys (0.1 × 0.5 ×
   25 = 1.25). Fitted on tuning seeds 100–102 at 24 and 72 batches, it gave break-even lengths of
   19.0 to 31.6 batches on VisA and KSDD2 and per-batch savings of at most 0.54, so it predicted
   that `sg_cost` never beats `static_free`. Its predictions for 144 batches were declared with 95%
   intervals and a criterion (at least 13 of 16 inside, no wrong sign where an interval excludes
   zero). On fresh seeds 1500–1509, 15 of 16 fell inside; the miss was M2AD camera, predicted
   exactly zero because no tuning seed retrained there. The model is supported. At 144 batches
   `sg_cost` cost 7.7% to 16.8% less than the rule with labels on VisA with all three backbones and
   on KSDD2 (Holm p ≤ 0.029), and stayed far dearer than the rule without labels. The intervals,
   fitted on three seeds, were wide, so this checks direction and size, not precision. Amendment 13 refitted the same model on ten practice seeds (110–119, never used before), added a
   declared interval floor of one chance retrain (the fix for the M2AD camera miss), and tested it
   at 216 batches, three times the longest fitted length, on fresh seeds 1600–1609. 14 of 16
   observed means fell inside their 95% intervals and all 12 signed predictions were right, so the
   declared criterion was met. Both misses were VisA with CLIP, where retraining saved more than the
   linear model predicted. `sg_cost` cost 6.8% to 16.9% less than the rule with labels on VisA with
   all three backbones and on KSDD2 (Holm p ≤ 0.020), was inconclusive elsewhere, and was far dearer
   than the rule without labels everywhere. Amendment 14 tried to fix that miss with a learning-curve term: on the practice seeds, run also
   at 144 batches, the saving per batch kept growing after 72 batches on every part, so the model
   took the saving per batch from the latest fitted segment (72 to 144 batches). On fresh seeds
   1700–1709 at 216 batches it met the same criterion (13 of 16 inside, 0 of 13 signed predictions
   wrong) with a lower mean error than the linear model (18.5 against 24.8 per run), and it
   correctly predicted that retraining would now also pay on MVTec AD 2's real lighting change (4.8%
   cheaper, Holm p = 0.016). But it still under-predicted VisA with CLIP (−145.9 observed, −52.4
   predicted), so its declared test of fixing that miss failed.
   Amendment 15 predicted each deployment from its own first 24 batches instead of from a population
   mean, because the CLIP miss came from a few seeds where the never-retrain model was hit hard by
   JPEG and heavy blur. The verified labels also score the old model, so the early cost difference
   is observable; the model D(L) = D(24) + (α + β·D(24)/16)(L − 24) was fitted per part on 40 seeds
   already used and declared before any run on fresh seeds 1800–1809 at 288 batches. All three
   declared criteria were met: 8 of 8 part means inside their 95% intervals (VisA with CLIP −272.1
   observed, −272.8 predicted), 73 of 80 deployments inside their own intervals, and a Spearman
   correlation of at least 0.5 on 4 of the 5 parts where retraining pays (MVTec AD 2: −0.02, no
   better than chance). `sg_cost` cost 4.6% to 25.9% less than the rule with labels on VisA, KSDD2
   and MVTec AD 2 (Holm p ≤ 0.023), 0.3% more under M2AD lighting (as predicted), and more than the
   rule without labels everywhere. The fitting seeds include Amendment 14's test seeds and the model
   form was chosen after seeing that miss; the test seeds were new.
   Amendments 16 and 17 asked how the model should adapt once a shift is confirmed. With the same
   200 labelled shifted images for every method (VisA, heavy blur and JPEG), refitting the head on
   frozen DINOv2 features raised shifted balanced accuracy from 0.666 to 0.782 (10 of 10 units, Holm
   p = 0.008); default-recipe LoRA (0.568), full fine-tuning (0.717) and CLIP zero-shot prompts
   (0.587) did worse. Because the default LoRA recipe failed to learn on several units, Amendment 17
   chose recipes on practice seeds and tested them on fresh seeds 1905–1909: tuned LoRA beat the
   refit by 0.026 (95% CI 0.008 to 0.046, 8 of 10 units, Holm p = 0.098) at 694 times the training
   compute and a 33 times larger registry artifact, so the declared rule that the refit is enough
   was not met; full fine-tuning did not beat the refit. The refit stays ShiftGuard's default; a
   LoRA candidate can go through the same gate where compute is cheap.
   Amendment 18 tested label-free adaptation, the alternative to buying evidence: self-training on
   the deployed model's own confident predictions (88% of them right). Over 240 units (fresh seeds
   2000–2009, DINOv2, CLIP and SigLIP, eight shifts) it was harmful in 46.7% of them, lowered defect
   recall from 0.719 to 0.591 and pushed shifted balanced accuracy below no update in 9 of 10 seeds.
   Gating the same label-free candidates on 120 verified images cut harmful updates to 2.5%, and the
   verified refit through ShiftGuard's gate cost 160.8 less per seed than no update; all five
   declared predictions held (Holm p = 0.010). Against us, the same verified refit without the gate
   was cheaper still, so the gate earns its labels on label-free, contaminated or faulty candidates,
   not on clean verified ones.
   Amendment 19 answered that result: a risk-tiered gate deploys a candidate trained on verified labels
   directly when the cross-validated noise estimate of its own labels is at most 0.20 (chosen on practice
   seeds), and sends mislabelled and label-free candidates through the full gate. Over 720 units (fresh
   seeds 2100–2109, three backbones, eight shifts; clean, 25%-mislabelled and label-free candidates) it
   cost 42.1 less per seed than gating every candidate and 104.4 less than gating none, with 3.1% harmful
   updates against 44.2% ungated; all three declared predictions held in 10 of 10 seeds (Holm p = 0.006).
   Against us: 0.6 points more harmful updates than gating every candidate (3.1% against 2.5%), and
   gating a mislabelled candidate cost more than not updating at all (470.7 against 438.7).
   Amendment 20 added a third tier: a verified candidate whose labels' noise estimate is at least 0.25
   (chosen on practice seeds) is refused without buying gate labels. On fresh seeds 2200–2209 it saved
   4.0 per seed against the tiered gate on simulated VisA shifts and 6.8 on real shifts (MVTec AD 2
   lighting, M2AD views and illuminations, Real-IAD camera positions), and on real shifts it cut harmful
   updates from 20.8% (deploying every candidate) to 1.7%; all four declared predictions held in 10 of 10
   seeds (Holm p = 0.008). Against us: on real shifts no policy raised shifted balanced accuracy, not
   updating was cheaper than any update (596.5 against 613.6), and the noise estimate, which reads hard
   data as noisy, refused 95% of correctly labelled candidates; the tiered gate never used its direct
   tier there.
   Amendment 21 found why the gate blocked every real-shift update: its label-noise check read hard data
   as wrong labels (correct labels scored 0.32 under real shifts, against a 0.1 limit). Checking instead
   the excess over the same estimate on the gate's own 120 verified holdout labels needs no new labels or
   thresholds. On fresh seeds 2300–2309 it cost 28.4 less per seed than the absolute check on VisA, still
   stopped every mislabelled VisA candidate that the gate without a noise check let through (10.4%), and
   on M2AD and Real-IAD let correctly labelled updates through: shifted balanced accuracy +0.021 with
   4,000 labels, with no harmful update against 12.2% when deploying every candidate; all five declared
   predictions held in 10 of 10 seeds (Holm p = 0.010). Against us: on real shifts the labels paid back
   only after about 15,000 later items, beyond the declared 1,600-item horizon, so not updating stayed
   cheapest there; the calibrated check cannot tell correct from mislabelled labels on real shifts; and
   on VisA Amendment 20's three-tier gate was cheaper still (386.3 against 402.4).
   Amendment 22 tried to combine the two: predict the calibrated check's reference from signals that need
   no new labels (the deployed model's uncertainty on shifted and clean images, and the noise estimate on
   its clean calibration labels), then deploy, refuse or gate on the predicted excess. On fresh seeds
   2400–2409 it cost 14.8 less per seed than the calibrated gate on VisA and 6.1 less on real shifts
   (Holm p = 0.008), but it was not clearly cheaper than the three-tier gate on real shifts (−2.0 per
   seed, 4 of 10 seeds higher, Holm p = 0.322), so the declared hypothesis was not supported. Also
   against us: on VisA it equalled the three-tier gate, on real shifts it made one harmful update (1.1%)
   by sending mislabelled candidates straight to deployment, and not updating stayed cheapest there
   (573.8 against 589.2).
   Amendment 23 gave the gate a stated error rate: promote only if the golden-set check passes and the 5%
   quantile of the candidate's balanced-accuracy gain over 2,000 paired bootstrap resamples of the 120
   verified holdout images is above zero (alpha = 0.05, fixed before any run; no label-noise estimate or
   tuned threshold). On fresh seeds 2500–2509 it promoted 18 of the 402 candidates that did not improve
   shifted test balanced accuracy (4.5%, 95% upper bound 6.6%), below the declared 5% on average, and both
   declared tests held (Holm p = 0.004). Against us: the upper bound does not exclude a rate above 5%;
   the tuned gate promoted a similar share (4.7%) and was cheaper on VisA (429.0 against 437.9) with
   fewer harmful updates (1.2% against 2.1%); and the exact-bound variant almost never promoted, costing
   more than not updating (471.6 against 447.7).
   Amendment 24 put the certified rule into the full streaming controller as an option (the default is
   unchanged) and ran every Amendment 8 scenario on fresh seeds 2600–2609 (eight parts, 7,040 policy
   runs). All three declared tests held (Holm p ≤ 0.016): the certified rule cut harmful updates per run
   from 0.099 to 0.047 for retraining on alarm through a gate, and from 0.017 to 0.006 for ShiftGuard
   (retraining on every alarm without a gate made 0.531), at about the same cost (69.3 against 69.2 per
   run for ShiftGuard). Against us: never retraining with the review rule stayed cheapest (68.6 per run),
   and the certified rule blocked more candidates (0.21 against 0.12 per run), some of which would have
   helped.
   Amendment 25 set out to bound the false-promotion rate below 5% rather than meet it on average: the same gate at a nominal
   level of 0.025, using a paired, class-balanced sign-flip test chosen on practice seeds, on 20 fresh
   seeds 2700–2719 (1,620 units). It promoted 20 of the 760 candidates that did not improve shifted test
   balanced accuracy (2.6%, 95% upper bound 3.8%), so the declared bound below 5% held, and both declared
   tests held (Holm p < 0.001). Against us: on VisA it was barely cheaper than not updating (462.4
   against 464.4) and dearer than the tuned gate (445.4) and the three-tier gate (396.0); on real shifts
   it approved almost nothing and not updating stayed cheapest (571.2 against 596.6); and the bootstrap
   bound at the same level would have missed the claim (4.3%, upper bound 5.8%).
   Amendment 26 ran ShiftGuard on a real ten-year stream: CLEAR-10, Flickr photos of 11 everyday object
   classes uploaded from 2004 to 2014 (everyday photos, not an inspection line), each class against the
   rest, through nine periods, on seven classes unseen in design and fresh seeds 2800–2809. Three of the
   four declared tests held (Holm p = 0.008): with a small first labelled set the gate raised balanced
   accuracy over not updating (0.958 against 0.949), and with 25% wrong labels it blocked every harmful
   update that updating every period made (0 against 2.84 and 2.86 per stream). The fourth failed: the
   gate was not clearly more accurate than updating every period (0.9579 against 0.9572, Holm p = 0.105),
   so the declared hypothesis was not supported. Against us: not updating was cheapest in every condition
   (for example 285.4 against 535.4 for the gate with the full start), because the frozen model barely
   drifted over ten years and the labels cost more than the errors they saved; and the gate still made
   0.83 harmful updates per stream with the small start, against 1.10 for updating every period.
   Amendment 27 kept Amendment 26's CLEAR-10 stream and bought labels only when the frozen nearest-
   neighbour drift test (Amendment 6) fired on 100 unlabelled photos of the new period, then gated the
   candidate. On seven unseen classes and fresh seeds 2900–2909 the test fired in 4% to 8% of periods,
   and all four declared tests held (Holm p = 0.008): against scheduled retraining it cost 680.6 less per
   stream than updating every period and 242.4 less than gating every period, made fewer harmful updates,
   and with wrong labels it made none, while the same trigger without the gate made 0.27 to 0.43 per
   stream. Against us: not updating stayed cheapest in every condition, by 3.9% to 5.3% (for example
   274.7 against 261.2 with the full start), and with the small start gating every period was more
   accurate (0.954 against 0.944).
   Amendment 28 repeated Amendment 27 with frozen CLIP ViT-B/16 features in place of DINOv2, with nothing
   retuned, on the seven unseen classes and fresh seeds 3000–3009. The drift test fired more often (18%
   to 28% of periods), and all four declared tests held again (Holm p = 0.008): ShiftGuard cost 603.8
   less per stream than updating every period and 193.1 less than gating every period, made fewer harmful
   updates, and with wrong labels made none, while the same trigger without the gate made 0.97 to 1.00
   per stream. Against us: not updating was cheaper still, by a wider margin than with DINOv2 (1.2 to 1.7
   times; for example 183.8 against 109.5 with the full start), because the drift test fires more often
   on CLIP features and the labels it then buys are not repaid.
   Amendment 29 added a price check to Amendment 27's rule: when the drift test fires, a label-free
   estimate of the rise in errors (average thresholded confidence on 500 unlabelled images) must cover
   the labels' declared price over one period (a rise of 0.02), a threshold set by the declared prices.
   On the seven unseen CLEAR-10 classes and fresh seeds 3100–3109 it bought labels in 9 of the 159
   periods where the drift test fired, cost within 1% of not updating (313.99 against 313.19 per stream,
   ratio 1.0025), and both declared tests held (Holm p = 0.004): it cost 17.8 less per stream than
   Amendment 27's rule and 698.9 less than updating every period. Against us: it was still not cheaper
   than not updating, it made no model more accurate, and on this stream it reduces to almost never
   updating; whether it buys labels when a change does raise errors is not tested here, and label-free
   signals missed heavy blur in Amendment 10.
   Amendment 30 repeated Amendments 27 to 29 on a second real, long-running stream: WCS camera traps
   (the collection the iWildCam benchmarks are drawn from; LILA BC, CDLA-Permissive), ten labels present
   in every year from 2008 to 2013, one period per year, 25,173 photos embedded with frozen DINOv2
   (FMoW-Time was planned first and dropped, unused, after its download was cut four times). Here errors
   do rise: new camera sites come online every year and the price-checked rule bought labels in 279 of
   1,119 periods where the drift test fired. On seven unseen labels and fresh seeds 3200–3209 the
   declared hypothesis was not supported. Three tests held (Holm p = 0.008): it cost 1,002.6 less per
   stream than updating every period and 108.6 less than Amendment 27's rule, and made 2.1 fewer harmful
   updates under wrong labels. With a full start and clean labels it was the cheapest policy (721.0
   against 745.0 for not updating), but that edge was not significant (7 of 10 seeds, Holm p = 0.105),
   and over all conditions it cost 2.3% more than not updating (790.7 against 773.2), so the point
   prediction failed. Camera-trap photos are not an inspection line.
8. **ShiftGuard still makes mistakes:** 0.50 harmful updates per seed, the faulty artifact promoted
   in 3 of 10 seeds (the gate tests the candidate, not the packaged artifact), and contaminated
   candidates passing the gate in 2 of 10 seeds.

## 6. Limitations and next steps

- Verified labels are replayed ground truth; the contaminated feed and the faulty deployment are
  injected. Stream batches are sampled with replacement from the stream split.
- Ten seeds per stage, re-splitting the same images (VisA, MVTec AD 2, KSDD2, Real-IAD, M2AD);
  intervals are wide. Most shifts are synthetic; MVTec AD 2's lighting, Real-IAD's camera positions
  and M2AD's views and lightings are real. The controller depends on its drift trigger: on Real-IAD the original trigger missed most
  of a harmful camera change; the nearest-neighbour test of Amendment 6 catches it. It was designed
  after seeing that failure, so Amendment 7 froze it and tested it on M2AD, where it caught a camera
  change and a lighting change it had never seen. Slow and partial changes (Amendment 8) are flagged
  less often (18.1% to 82.5% of checks) and are mixtures of edits or recorded conditions, not recorded
  slow drift. The large Amendment 8 saving comes from a classic reject rule, not from the controller,
  and on weak heads it nears reviewing everything; retraining on reviewed items (Amendment 9)
  beat it only under strong shifts, significantly only on KSDD2; over longer deployments (Amendment
  10) it beat the rule on VisA and KSDD2 only, and the rule without bought labels was cheapest; buying
  fewer labels did not change that on tuning seeds (post hoc break-even label price at most 0.034). No production
  stream with real label costs is public. `sg_review` was designed after earlier results and
  tested only on fresh seeds; its DINOv2 advantage depends on the price of review.
- The release gate checks the shipped model on the golden-gate half of validation (never fitted):
  it guards against a broken release, it is not an estimate. The Amendment 1 registry model failed
  it and the previous release was kept, by a rule added afterwards (`docs/RELEASE.md`).
- DINOv2 latency on the 2-core GitHub Actions runner is 107 ms per image plus 0.23 ms for the head.
- The published features come from the CPU workflow. The executed Colab notebook (T4 GPU)
  re-extracted 200 images under each of the 9 variants and matched the release (minimum cosine 1.0),
  and its full `dvc repro` gave all six confirmatory differences exactly; the other embeddings were
  not re-extracted on a GPU.
- Next: declare and test `sg_review` against widened review alone with CLIP and SigLIP (so far
  post hoc), and the nearest-neighbour drift test on another real viewpoint change.
