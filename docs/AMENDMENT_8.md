# Amendment 8 to the pre-registration (dated 18 December 2026, IST)

Written and committed **before** any run on the seeds below (1200–1209). The commit that adds this
file is the record. Every earlier result, Amendments 1–7 included, stays reported unchanged.

## 1. Why

A strict main-conference review of the Amendment 7 version names three gaps:

1. **The cost saving is small.** `sg_review` beat never-updating by about 5% (Amendments 6 and 7)
   and about 0.5% on Real-IAD (Amendment 5), and the saving came from the review step, not from
   retraining.
2. **Only sudden changes were tested.** Every shifted scenario so far switches all images at one
   batch. Real lines often change slowly (a lamp ageing, dirt building up) or on part of the line
   (one of several cameras).
3. **Few strong baselines and ablations** for the parts that matter: how much does the review rule
   add, and how much does the controller add on top of it?

## 2. What was looked at before this declaration (tuning seeds only)

All design work used the VisA tuning seeds **100–102** with DINOv2, the seeds every earlier
threshold was chosen on. Nothing was run on seeds 1200–1209. One smoke check ran MVTec AD 2 on
tuning seed 100 with two policies (`static`, `sg_chow`) and the two new external scenarios, only
to confirm that the code runs and that about 30% of post-change images come from the shifted
photographs in `ext_partial`; nothing was changed after it.

**Diagnosis (tuning seeds, six tuning scenarios).** A run costs about 85 on average: about 45–50
for wrong automatic decisions (out of 600 items), about 30 for verified labels (the same for every
policy) and about 6 for about 60 reviewed items. Reviewing about 35 more items on blur cut wrong
decisions by about 8, so a review (cost 0.1) was buying back far more than it cost. The fixed
review band around the threshold is much narrower than the declared costs justify.

**The rule (Chow, 1970).** With calibrated probabilities, sending an item to a person is cheaper
in expectation than deciding it automatically exactly when the automatic decision's error
probability exceeds the cost ratio c = cost of a review / cost of a wrong decision. With the
declared costs (`params.yaml: costs`, unchanged since Amendment 1) c = 0.1 / 1 = **0.1**. The
error probability is 1 − p for an item decided defective and p for an item decided normal, where
p is the calibrated defect probability the model already outputs. The rule is added to the
existing review band (an item is reviewed if either says so). **c is fixed by the declared costs;
it was not tuned**, and no other setting changes. Every retrained candidate gets the same rule.

**Prototype numbers on tuning seeds 100–102 (VisA, DINOv2), reported as found.** Mean cost per
run over the six tuning scenarios: `static` 85.3, `sg_review` 83.8, `unc_review` 82.9;
with the rule, `static_chow` 52.7, `unc_review_chow` 53.1, `sg_chow` 54.1. The rule cut wrong
automatic decisions from about 45 to about 6–7 per run while reviewing about 150 items instead of
60–80. **The controller added nothing on top of the rule there**: `sg_chow` was slightly more
expensive than `static_chow` (contaminated and failed-update streams: an unnecessary retrain, and
the uncertainty rule's extra reviews). On the six new slow and partial VisA scenarios (same seeds):
`static_chow` 50.3, `sg_chow` 50.7, `static` 88.5, `drift_only` 104.6 (0.2 harmful updates per
run), `drift_gate` 107.6 (0.2), `sg_chow` and `sg_review` 0.0 harmful updates and no retrains.

So the expected picture, written down now: the cost-aware rule, not the controller, is what makes
the cost saving large; the controller's contribution is safety (no harmful updates where
retrain-on-alarm policies make some). Family G (section 6) tests the controller's own cost
contribution honestly in both directions.

## 3. New scenarios: slow and partial changes

The stream is unchanged (24 batches of 25, change at batch 8, label rate 0.5, label delay 2).

| Scenario | Data | After the change |
|---|---|---|
| `gradual_blur`, `gradual_lighting`, `gradual_camera_shift` | VisA, KSDD2 (synthetic shifts) | share of shifted images k/8 in the k-th batch after the change, all of them from batch 15 on |
| `partial_blur`, `partial_lighting`, `partial_camera_shift` | VisA, KSDD2 | a fixed 30% of images shifted |
| `ext_gradual` | MVTec AD 2, Real-IAD, M2AD (real photographs) | each slot drawn from the shifted photographs with probability k/8, then 1 |
| `ext_partial` | MVTec AD 2, Real-IAD, M2AD | each slot drawn from the shifted photographs with probability 0.3 |

In the synthetic-shift worlds an image belongs to the shifted share when a fixed per-image uniform
number (drawn once per seed) is below the share, so a partial change always hits the same images
and the oracle scores the test split with the same per-image rule. In the real-photograph worlds
the oracle scores the regular test photographs plus the same share of the shifted ones. The ramp
length (8 batches) and the partial share (30%) are fixed here (`params.yaml: amendment8`). The
shift kinds are the existing blur, lighting and camera-shift transforms and the existing real
changes (MVTec AD 2 lighting, Real-IAD camera position, M2AD camera view and lighting). Every
earlier scenario draws exactly the same images as before: with the same installed packages, the
new code and the code before this amendment give identical per-run results (checked on the VisA
tuning seeds and on MVTec AD 2 seed 1000 for six policies), and the new policies and scenarios are
only run when named.

## 4. Policies and baselines

Thirteen policies per run: the originals `static`, `unc_review`, `drift_only`, `drift_gate`,
`ddm_gate`, `shiftguard`, `sg_review`, and the same policies with the cost-aware rule:
`static_chow`, `unc_review_chow`, `drift_only_chow`, `drift_gate_chow`, `ddm_gate_chow`,
`sg_chow`. The `_chow` versions differ only in the review rule, so each pair is an ablation of the
rule and `sg_chow` versus `static_chow` isolates the controller.

## 5. Parts, seeds and frozen settings

Fresh seeds **1200–1209** (never used before) in eight parts:

| Part | Data | Backbone | Thresholds |
|---|---|---|---|
| `visa_dinov2`, `visa_clip`, `visa_siglip` | VisA, 16 scenarios (10 earlier + 6 new) | DINOv2-S/14, CLIP B/16, SigLIP B/16 | each backbone's frozen thresholds (Amendment 3) |
| `ksdd2` | KolektorSDD2, 16 scenarios | DINOv2 | DINOv2's, transferred |
| `mvtec2`, `realiad`, `m2ad_view`, `m2ad_light` | real changes, 6 scenarios (4 earlier + 2 new) | DINOv2 | DINOv2's, transferred |

Frozen as committed before this amendment: the drift detector `ks_or_nn` (Amendment 6), controller
rules R1–R6, the gate, costs, splits recipe, models and features. Real-IAD features come from the
Amendment 5 encrypted cache through the existing secret (no new data access); M2AD features from
the Amendment 7 cache.

## 6. Declared tests

Unit: per seed, a policy's total over the stated scenarios of a part; per-seed paired difference;
exact two-sided sign-flip test over the 10 seeds (all 1,024 sign patterns); Holm within each
family; a comparison holds when its Holm-adjusted p is below 0.05.

**Family E: is the deployed system cheaper than never updating? (8 tests)** In each part, cost
`sg_chow` − `static`, every scenario of the part.

**Family F: slow and partial changes (16 tests).** In each part, over the new scenarios only:
cost `sg_chow` − `static`, and harmful updates `sg_chow` − `drift_only_chow`.

**Family G: does the controller add cost value beyond the rule? (8 tests)** In each part, cost
`sg_chow` − `static_chow`, every scenario. No direction is claimed: a significant result in either
direction is reported as found, and an inconclusive one means the controller's value here is
safety, not cost.

Everything else is exploratory and labelled so: `sg_chow` versus `sg_review`, `unc_review_chow`,
`drift_gate_chow` and `ddm_gate_chow`; `static_chow` versus `static`; harmful updates of
`drift_gate_chow` versus `drift_only_chow`; decision errors; per-scenario tables; saving shares;
and how often the frozen drift trigger flags slow and partial changes for `static` (descriptive,
pre-change share reported beside it). Results are reported whichever way they go.

## 7. Data handling

As in Amendments 5–7: no images, file lists or features from Real-IAD or M2AD are committed or
published; jobs publish aggregates only (per-run counts and costs, trigger shares, hashes and
provenance) to the `amendment8-results` branch. Everything runs on GitHub's free CPU runners.

## Note added 18 Dec 2026, about 22:05 IST, while the declared runs were in progress (exploratory)

The first finished jobs showed that on the hardest real data (M2AD) the rule sends almost every
item to a person, because at the declared prices a review (0.1) is far cheaper than a wrong
decision (1) and the frozen head is often wrong there. Whether the saving survives a dearer review
is therefore the obvious question, so one **exploratory** sensitivity run was added after seeing
those jobs: the same seeds with a review priced at 0.3 (so c = 0.3), for VisA with DINOv2, MVTec
AD 2, Real-IAD and M2AD camera, and five policies (`static`, `static_chow`, `sg_review`, `sg_chow`,
`drift_only_chow`). It is not part of families E, F or G and is labelled exploratory wherever it
is reported. Nothing in the declared analysis changes.

Correction (added with the results): the note above was committed at 16:03 UTC on 18 Dec 2026
(21:33 IST, commit 6c7c96d), not at about 22:05 IST as its heading says. The declared runs were
started from commit 92604cd at 15:54 UTC; the sensitivity runs from 6c7c96d at 16:03 UTC.
