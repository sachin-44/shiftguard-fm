# Amendment 9 to the pre-registration (dated 18 December 2026, IST)

Written and committed **before** any run on the seeds below (1300–1309). The commit that adds this
file is the record. Every earlier result, Amendments 1–8 included, stays reported unchanged.

## 1. Why

Amendment 8 found that the cost-aware review rule (Chow's rule) cut cost by 34–63% against never
updating, and that the controller added nothing beyond the rule: Family G (cost of `sg_chow` minus
`static_chow`, a model that never retrains but uses the same rule) was inconclusive on seven of
eight parts and significantly worse on KSDD2. A strict reviewer will ask whether retraining can
save money **beyond** the rule at all, and if not, why not. This amendment tests one honest method
change aimed at that question and measures how much room the rule leaves for any retraining.

## 2. What was looked at before this declaration

All design runs used the tuning seeds **100–102**: VisA with DINOv2 (the six tuning scenarios, the
six Amendment 8 slow and partial scenarios, and the tuning-only `noise` scenario) and MVTec AD 2
(its six scenarios). Nothing was run on seeds 1300–1309. The already published Amendment 8 results
(seeds 1200–1209) were also read, for the descriptive ceiling below; no setting was chosen from them.

**Diagnosis.**

1. **The controller rarely retrains.** On the VisA tuning runs `sg_chow` retrained 0.08 times per
   run. Its only retrain trigger is a verified drop in balanced accuracy, which the review rule
   mostly prevents from showing.
2. **Reviewed images are thrown away.** The rule sends about a quarter of all images (VisA) to a
   person, and the person's decision is a label, but no policy used it to train.
3. **The label check blocks almost every candidate on harder data.** The check (Amendment 1) blocks
   a retrain when the cross-validated disagreement of the recent verified labels exceeds 0.10 (tuned
   on VisA). On clean MVTec AD 2 labels the same measure is 0.10–0.19, because the task is hard, not
   because the labels are wrong: 18 of the 24 candidates of a retrain-every-6-batches policy on MVTec
   AD 2 (tuning seeds 100 and 101) failed it, only 4 of them on the contaminated stream where blocking
   is right, including a candidate whose held-out cost was a third of the deployed model's.
4. **The rule leaves little to win back.** In the Amendment 8 results, the extra cost a change
   causes under the rule alone (`static_chow` on the changed scenario minus `static_chow` on the
   unchanged one, same seed) is below 10 per run, the declared price of one unneeded retrain, on
   most changed scenarios. It is large only for strong changes (heavy blur, JPEG, lens dirt, and
   most changes for CLIP and SigLIP).

## 3. The method change: learning from the reviews (`sg_learn`)

`sg_learn` is ShiftGuard's decision table (rules R1–R6, the gate, rollback) with the cost-aware
review rule of Amendment 8 and four changes. Nothing else changes.

1. **Review labels.** Every reviewed image comes back with the reviewer's label after the same
   2-batch delay, at no extra price (the review is already paid). It is the same QA feed as the
   verified labels, so in the contaminated streams it is flipped at the same rate. Review labels are
   only used to **fit** a candidate. Every check, calibration split and gate holdout still uses only
   the random verified labels, because reviewed images are the hard ones and not a fair sample.
2. **Cost trigger (rule R7).** When the table would continue or investigate, outside the cooldown and
   with at least `min_labels` recent verified labels: estimate the deployed model's cost per image
   now (`controller.cost_per_item`: its review share on the last 4 batches of inputs plus its share
   of wrong automatic decisions on the recent random verified labels) and compare it with the cost
   per image the model was expected to run at (at first, measured on the golden-gate images; after
   each retrain attempt, the gate's estimate for the model that is then deployed). Retrain when the
   excess, over the payback horizon already declared for the budget rule (`budget_rule.horizon_items`
   = 200 images), exceeds the price of a retrain (`costs.unnecessary_retrain` = 10). No new constant.
3. **Cost gate.** The balanced-accuracy gain check of the gate is replaced by a cost check: the
   candidate, with the same review rule, must not have a higher estimated cost per image than the
   deployed model on the held-out random verified images and the recent inputs
   (`params.yaml: amendment9.min_cost_gain` = 0; no other value was tried). The golden check, the
   label check and the packaging check stay.
4. **Label check relative to the task.** The label check measures the **excess** disagreement: the
   disagreement of the recent verified labels minus the same measure on trusted labelled images (the
   clean calibration split). The limit (0.10) is unchanged. A hard task is then no longer mistaken
   for a bad QA feed. In the contaminated tuning streams the measure rose by about 0.25–0.35 once the
   recent window was full of flipped labels, so those labels are still blocked.

**Fair baselines.** `drift_gate_learn` (retrain on every drift alarm) and `periodic_learn` (retrain
every 6 batches) get exactly the same review labels, cost gate and relative label check, so the
comparison isolates the trigger. All learning policies buy the same random verified labels as every
other policy (label rate 0.5).

**Prototype numbers on the tuning seeds, reported as found** (mean cost per run). The first
prototype had changes 1–3 only; change 4 was added after the MVTec AD 2 diagnosis above, and the
numbers below are for the final code.

| Tuning runs | static_chow | sg_chow | sg_learn | drift_gate_learn | periodic_learn |
|---|---|---|---|---|---|
| VisA DINOv2, 12 scenarios | 51.5 | 52.4 | 52.3 | 65.4 | 68.9 |
| VisA DINOv2, `noise` only (strong tuning shift) | 64.6 | 61.3 | 61.6 | 66.9 | 71.1 |
| MVTec AD 2, 6 scenarios | 80.6 | 80.2 | 83.3 | 105.9 | 100.5 |

So the expected picture, written down now: learning from the reviews does **not** make retraining
pay beyond the rule on these streams, except perhaps on strong changes, because the rule already
absorbs most of what a change costs; retrain-on-alarm and periodic retraining cost clearly more.
The tests below can show this, or the opposite, on fresh seeds.

## 4. Runs

* Seeds **1300–1309** (never used before), the eight parts of Amendment 8 (VisA with DINOv2, CLIP
  and SigLIP; KSDD2; MVTec AD 2; Real-IAD; M2AD camera; M2AD lighting), each part's full Amendment 8
  scenario set, the frozen drift check of Amendments 6–8 (`ks_or_nn`).
* Policies: `static`, `static_chow`, `sg_chow`, `sg_learn`, `drift_gate_learn`, `periodic_learn`.
* GitHub's free CPU runners, workflow `.github/workflows/amendment9.yml`, the same data steps as
  Amendment 8; only aggregates are published (branch `amendment9-results`), merged with
  `scripts/merge_amendment9.py`. No GPU hours and no new data access.

## 5. Declared tests

Per part, totals over the part's scenarios per seed, paired over the 10 seeds, exact two-sided
sign-flip test (as in every earlier amendment), Holm correction within each family.

* **Family H (primary): retraining beyond the rule.** Cost, `sg_learn` − `static_chow`, every
  scenario, 8 tests.
* **Family I.**
  (a) cost, `sg_learn` − `static_chow`, on the strong held-out shifts only (`heavy_blur`, `jpeg`,
  `lens_dirt`; the four transform-world parts);
  (b) cost, `sg_learn` − `periodic_learn`, every scenario, 8 parts;
  (c) harmful updates, `sg_learn` − `drift_gate_learn`, every scenario, 8 parts. 20 tests.
* **Declared secondary analysis** (no correction): the same runs with an unneeded retrain priced at
  0 instead of 10 (cost recomputed from the recorded counts), `sg_learn` and `periodic_learn` −
  `static_chow`. This shows whether learning would pay if retraining were free.
* **Declared descriptive analysis:** the ceiling of section 2.4 on the new seeds, and the cost of
  the rule if it bought no verified labels at all (`static_chow` never uses them), reported beside
  every policy, because a rule-only system does not need them.

Everything else is exploratory and labelled so. Whatever comes out is reported in every document,
with Amendments 1–8 unchanged.

## Pipeline fix before any result (2026-12-18)

The first dispatch of the runs stopped before producing any result: the split files only had
columns for seeds up to Amendment 8, so the KSDD2 jobs failed and the run was cancelled. Nothing
was published. The fix adds the Amendment 9 seeds to the split generation (VisA:
`splits_amendment9.csv` with its own leakage audit; KSDD2: new columns in `splits.csv`, each
seed drawn independently, so earlier seeds' splits are unchanged). The method, the policies, the
tests and the seeds above are unchanged.
