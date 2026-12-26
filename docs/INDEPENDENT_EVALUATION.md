---
title: "ShiftGuard-FM: complete report for an independent evaluator"
subtitle: "Safe model updating for foundation-model visual inspection under distribution shift"
date: "25 December 2026"
---

# How to read this report

This report is written for an evaluator who has never seen the project. Part A (sections A1 to A9)
is a self-contained summary: the problem, the system, how it was tested, the initial run and every
later amendment (thirty-three tested stages, run in sequence, plus one design dropped before testing) with what held and what failed, the datasets and their licences, the main
weaknesses, and how to reproduce every number. Part B is the full evidence file, stage by stage; it
links to the detailed result tables in the repository.

Every number here is copied from a result file in the public repository
(<https://github.com/sachin-44/shiftguard-fm>). About 350 of them are listed in `docs/claims.yaml`
and re-checked against the result files on every push (`make verify`). Section A8 describes how to
regenerate them from the released files; some stages also need their own data access and workflows.

Results that go against the project are reported next to those that favour it. Where a declared
hypothesis failed, it is marked **not supported** and kept.

# A1. The problem

A frozen foundation model (for example DINOv2) makes it cheap to build an inspection classifier
that accepts, rejects or sends a part to a person. In production the inputs change: lighting,
focus, camera mount, compression, dirt on the lens, new sites. Drift monitors raise alarms, but
many alarms are harmless, and retraining on every alarm can ship a worse model when the new labels
are wrong or the new model is packaged with a fault. The project asks one operational question:
**when inputs change, should the system retrain, look closer, alert, roll back or do nothing, and
when is each worth its cost?**

# A2. The system

- **Backbone:** frozen DINOv2-S/14 (CLIP ViT-B/16 and SigLIP ViT-B/16 in later stages). Only a
  small head is trained.
- **Head:** scaler, PCA to 128 dimensions, logistic regression, Platt calibration, and a review band
  that sends uncertain parts to a person.
- **Controller (six rules, first match wins):** roll back a newly promoted model that is worse
  than the previous one; alert instead of retraining when the recent labels look unreliable;
  retrain when verified balanced accuracy has dropped (with an 80% Wilson bound); alert
  production when the defect rate moves but accuracy does not; investigate (buy more verified
  labels) on input drift; otherwise continue.
- **Gate:** a candidate model is promoted only if it loses no more than 0.03 balanced accuracy on a
  fixed golden set, gains on held-out recent labels, and its training labels do not look noisy.
  Later stages replaced the label-noise threshold by a calibrated check (Amendment 21) and by a
  bootstrap or sign-flip lower bound with a stated error rate (Amendments 23 and 25).
- **Drift tests:** a Kolmogorov-Smirnov rule on principal components (Evidently's defaults), plus,
  from Amendment 6, a nearest-neighbour test (cosine distance of each image to its nearest training
  embedding, window median against resampled reference windows, alpha 0.01).
- **Review rule (Amendment 8):** Chow's classic reject rule, with the threshold set by the ratio of
  the declared prices of an error and a review. It has no tuned parameter, but it relies on calibrated
  probabilities and assumes a correct reviewer with unlimited capacity.
- **Cost-aware triggers (Amendments 27 to 30):** buy labels only when the drift test fires
  (Amendment 27), and only when a label-free estimate of the rise in errors (average thresholded
  confidence on 500 unlabelled images) covers the labels' declared price (Amendment 29).
- **MLOps stack, each with a real job:** DVC pipeline, MLflow tracking and registry (champion and
  previous aliases, rollback), Evidently reports, FastAPI service, Streamlit console, Docker image
  smoke-tested in CI, GitHub Actions for every run, and a Colab GPU reproduction.

**Declared operational cost per run** (fixed before Amendment 1 and kept since; Run 1 used an earlier
version without the label and review prices; sensitivity to the prices is reported): decision errors
+ 25 x harmful updates + 10 x unneeded retrains + 0.1 x each verified label bought + 0.1 x each item
sent to human review. A **harmful update** is a promotion after which balanced accuracy on held-out
test images under the current conditions falls more than 0.02 below the replaced model's. Policies
never see those images.

# A3. How it was tested

- **Pre-registration.** Each tested stage was written down and committed to the public repository,
  with its predictions, before any run on its test seeds. The sequence was adaptive: each stage was
  chosen after seeing the earlier ones, so the programme is not one prospectively fixed study.
  Amendment 11 was dropped at design and never tested. Commit hashes and times are
  in each `docs/AMENDMENT_N.md` and in Part B.
- **Practice versus test.** Thresholds and design choices were made on practice seeds (100 to 102,
  and 110 to 119 once) and, from Amendment 26, on practice classes. Tests used randomisation seeds never used
  before (300 to 3209 across stages), mostly re-splitting the same image collections, and, where
  possible, classes or labels unseen in design.
- **Statistics.** Policies are compared on identical streams, per seed. Exact two-sided sign-flip
  test or Wilcoxon signed-rank test over seeds, 95% percentile bootstrap intervals, and Holm
  correction within each declared family. A corrected p of 0.05 or more is called inconclusive,
  never equivalence. With ten seeds the smallest attainable exact p is 0.002.
- **Baselines (twelve):** never update (`static`); never retrain but widen review under drift
  (`unc_review`); retrain on every drift alarm (`drift_only`); the same trigger through the gate
  (`drift_gate`); periodic retraining (period tuned); shadow deployment; the Drift Detection Method
  alone and through the gate (`ddm`, `ddm_gate`); label-matched versions of four retraining
  baselines; plus eight ablations, each removing one component. Later stages add update every
  period, gate every period, LoRA, full fine-tuning, CLIP zero-shot prompts and label-free
  self-training.
- **Only declared tests count as findings.** Everything else is labelled exploratory.

# A4. Datasets and licences

| Dataset | What changes | Size used | Licence | What is in the repository |
|----------|--------------|----------|----------|----------|
| VisA (6 categories) | Simulated: lighting, blur, noise, heavy blur, camera shift, JPEG, lens dirt, prevalence, wrong labels, faulty deployment | 4,709 images, 600 defective | CC BY 4.0 | Features and results |
| MVTec AD 2 | Real lighting change | Test sets as published | CC BY-NC-SA 4.0 | Features and results |
| KSDD2 | Different product and camera; simulated shifts | 3,335 images, 356 defective | CC BY-NC-SA 4.0 | Features and results |
| Real-IAD | Real camera position change (positions 1-3 to 4-5) | 151,050 images, 30 products | CC BY-NC-SA 4.0, research only, gated | Aggregates only |
| M2AD | Real view change and real lighting change | 119,760 images, 10 products | Apache-2.0 | Aggregates only |
| CLEAR-10 | Real ten-year drift of everyday photos, 2004-2014 (not inspection) | 39,028 readable images, 11 classes | CC BY 4.0 | Results only |
| WCS Camera Traps (source of iWildCam) | New camera sites each year, 2008-2013 (not inspection) | 25,173 photos, 10 labels | CDLA-Permissive 1.0 | Results only |
| FMoW (WILDS) | Planned for Amendment 30 | Not used | Planned use within licence | Nothing: the download was cut four times and the dataset was dropped unused |

Leakage audit (VisA): near-duplicate images are grouped and kept in one split; 0 exact and 0 near
duplicates across splits for every seed used. One planned VisA category failed the audit and was
replaced before the confirmatory run.

# A5. All thirty-three stages at a glance

"Held" means every declared test of that stage came out as predicted with Holm p below 0.05. It
is a within-stage verdict, not programme-wide confirmation or evidence of external validity. Costs are per seed
or per stream as stated in Part B; negative differences favour ShiftGuard's variant.

| Stage (test seeds) | Question | Declared result | Key numbers, including those against us |
|-------------|---------------|----------|-------------------------------------------|
| Run 1 (300-309) | Does the gate reduce harmful updates? | Primary held | 5.2 fewer harmful updates per seed than retraining on every alarm (10/10 seeds, p = 0.002). Against: errors versus never updating inconclusive (Holm p = 0.102); total cost about equal. |
| A1 (400-409; MVTec AD 2 500-509) | Fresh seeds, priced labels, second dataset | Safety held; cost against us | 6.1 fewer harmful updates. Against: once labels are priced it costs 150.0 more per seed than never updating (Holm p = 0.018). Leave-one-category-out under-powered (smallest Holm p 0.094). |
| A2 (600-609) | A fix for the label cost | Primary held; gap remains | The fix cost 65.0 less than ShiftGuard (p = 0.002) but 60.9 more than never updating (Holm p = 0.012). |
| A3 (700-709; 510-519) | Widen review instead of buying labels; three backbones; DDM | Held | 17.8 cheaper than never updating (p = 0.006); 121.8 (CLIP), 107.3 (SigLIP), 21.9 (MVTec AD 2) cheaper; 243.8 cheaper than DDM. Against: designed after earlier results; gain comes from review; ties `unc_review` (Holm p = 0.625). |
| A4 KSDD2 (800-809) | A different product, thresholds frozen | Safety held; cost inconclusive | 6.7 fewer harmful updates (Holm p = 0.008). Cost advantage inconclusive (Holm p = 0.21). |
| A5 Real-IAD (900-909) | A real camera change | Safety inconclusive | The frozen drift test flagged 1.5% of post-change batches, so almost nothing retrained (-0.2, Holm p = 1.000). Review-based variant 3.6 cheaper than never updating (Holm p = 0.008), from review alone. |
| A6 (1000-1009) | A nearest-neighbour drift test | Held | Flagged 94.8% of post-change checks on Real-IAD; 1.0 fewer harmful updates per seed (Holm p = 0.008); earlier safety results held on VisA, MVTec AD 2, KSDD2. Against: designed after the A5 failure. |
| A7 M2AD (1100-1109) | The frozen test on unseen data | Held | 94.4% of checks flagged after a camera change, 96.9% after a lighting change, no false alarms (Holm p = 0.002); 1.0 fewer harmful updates (Holm p = 0.016). |
| A8 (1200-1209) | Slow and partial changes; price-set review rule | Held, but the saving is the rule's | 34.3% to 63.0% cheaper than never updating on all eight data and backbone combinations (Holm p = 0.016). Against: never updating with the same rule cost the same on Real-IAD and M2AD; on KSDD2 the controller cost 22.4 more (Holm p = 0.016). |
| A9 (1300-1309) | Retraining on reviewed items | Mostly not supported | Not cheaper than the rule alone on any combination; 52.7 to 266.3 cheaper than scheduled retraining (Holm p = 0.039). |
| A10 (1400-1409) | Three-times-longer deployments | Mixed | Cost-triggered retraining 2.1% to 13.0% cheaper than the rule with labels on VisA and KSDD2. Against: 2.4% dearer on MVTec AD 2; the rule that buys no labels beat every policy that buys them by 32.7% to 53.5%. |
| A11 | Retraining on far fewer labels | Stopped at design | Lost to the rule without labels on practice seeds; no fresh-seed run (`AMENDMENT_11_DESIGN.md`). |
| A12 (1500-1509) | A model of when retraining pays | Held | 15 of 16 observed means inside their declared 95% intervals at 144 batches. Intervals were wide (fitted on three seeds). |
| A13 (1600-1609) | The model refitted on ten practice seeds | Held | 14 of 16 inside, 12 of 12 signs right, at 216 batches. Misses: VisA with CLIP. |
| A14 (1700-1709) | A learning-curve variant | Fix not supported | Criterion met (13 of 16) with lower error (18.5 against 24.8), but the declared fix for VisA with CLIP failed (-145.9 observed, -52.4 predicted). |
| A15 (1800-1809) | Predict each deployment from its first 24 batches | Held | 8 of 8 part means and 73 of 80 deployments inside their intervals; Spearman at least 0.5 on 4 of 5 parts (MVTec AD 2: -0.02). |
| A16 (1900-1904) | How to adapt | Held | Head refit raised shifted balanced accuracy from 0.666 to 0.782 (Holm p = 0.008); default LoRA 0.568, full fine-tuning 0.717, CLIP zero-shot 0.587. |
| A17 (1905-1909) | Tuned LoRA | Declared rule not met | Tuned LoRA beat the refit by 0.026 (Holm p = 0.098) at 694 times the compute. |
| A18 (2000-2009) | Label-free self-training | Held | Ungated self-training harmful in 46.7% of units; gated 2.5%; gated verified refit 160.8 cheaper than no update (Holm p = 0.010). |
| A19 (2100-2109) | A risk-tiered gate | Held | 42.1 cheaper than gating everything, 104.4 cheaper than gating nothing; harmful 3.1% against 44.2% ungated (Holm p = 0.006). Against: 0.6 points more harm than gating everything. |
| A20 (2200-2209) | A three-tier gate, simulated and real shifts | Held | Harmful updates on real shifts cut from 20.8% to 1.7% (Holm p = 0.008). Against: on real shifts not updating was cheaper than any update (596.5 against 613.6); 95% of correct candidates refused. |
| A21 (2300-2309) | A calibrated label-noise check | Held | 28.4 cheaper than the absolute check; real-shift balanced accuracy +0.021 with no harmful update (Holm p = 0.010). Against: labels pay back only after about 15,000 items, beyond the 1,600-item horizon. |
| A22 (2400-2409) | A unified gate | **Not supported** | Not clearly cheaper than the three-tier gate on real shifts (-2.0, Holm p = 0.322). |
| A23 (2500-2509) | A gate with a stated error rate | Held | Promoted 4.5% of non-improving candidates (18 of 402; 95% upper bound 6.6%). Against: the upper bound does not exclude rates above 5%. |
| A24 (2600-2609) | The bootstrap lower-bound gate inside the full controller | Held | Harmful updates per run 0.017 to 0.006 at about the same mean cost (69.3 against 69.2; equivalence not tested) (Holm p at most 0.016). Against: never retraining with the rule cheapest (68.6). |
| A25 (2700-2719, 20 seeds) | Bound the false-promotion rate below 5% | Held | 2.6% of 760 non-improving candidates promoted, 95% upper bound 3.8%. Against: on VisA barely cheaper than not updating (462.4 against 464.4), dearer than the tuned gate (445.4). |
| A26 CLEAR-10 (2800-2809) | A real ten-year stream | **Not supported** (3 of 4) | Small-start balanced accuracy 0.958 against 0.949; wrong-label harm 0 against 2.84 and 2.86 per stream. Against: not clearly better than updating every period; not updating cheapest. |
| A27 CLEAR-10 (2900-2909) | Update only when the drift test fires | Held | 680.6 cheaper per stream than yearly retraining, 242.4 cheaper than gating every period (Holm p = 0.008). Against: not updating 3.9% to 5.3% cheaper. |
| A28 CLEAR-10, CLIP (3000-3009) | The same with a second backbone | Held | 603.8 and 193.1 cheaper (Holm p = 0.008). Against: updating cost 1.2 to 1.7 times as much as not updating. |
| A29 CLEAR-10 (3100-3109) | Buy labels only if the saving covers their price | Held | Within 1% of not updating (313.99 against 313.19); 17.8 cheaper than A27's rule, 698.9 cheaper than yearly retraining (Holm p = 0.004). Against: still not cheaper than never updating; almost never updates on this stream. |
| A30 camera traps (3200-3209) | The same rules where errors really rise | **Not supported** | 1,002.6 cheaper than yearly retraining, 108.6 cheaper than A27's rule, 2.1 fewer harmful updates with wrong labels (Holm p = 0.008). Against: with a full start and clean labels cheapest (721.0 against 745.0 for never updating) but not significant (Holm p = 0.105); overall 2.3% dearer than never updating (790.7 against 773.2). |
| A31 baselines (re-used 3100-3109, 3200-3209) | RAR, UPF, CARA-CT, reject-all, plain statistical gate | **Not supported (6 of 9)** | The price-checked rule beat RAR, the plain gate, CARA-CT and UPF on CLEAR-10 and CARA-CT and UPF on camera traps (Holm p = 0.018); the two declared losses to RAR and the plain gate did not happen. Against: never updating stayed cheapest (312.1 and 773.4 per stream). Seeds re-used. |
| A32 recoverable error (3300-3309, 3400-3409) | Label only where candidate and deployed model disagree; deploy when the bounded saving pays | **Supported (7 of 7; same in a repeat on the same seeds)** | Recovered 39% (CLEAR-10) and 56% (camera traps) of the hindsight oracle's saving; 17.9 and 63.2 cheaper per stream than never updating, and cheaper than RAR and the plain gate (Holm p = 0.014). Against: more harmful updates than never updating (0.03 and 0.10 per stream), no gain with wrong labels and a full start, test labels re-used, runs differ slightly by processor (98.3% and 82.7% of costs equal). |
| A33 unseen stream (3500-3509) | The frozen A32 method on Snapshot Serengeti 2010-2015, untouched by any earlier round | **Supported (4 of 4; same in a repeat on the same seeds)** | 93.4 cheaper per stream than never updating, cheaper than RAR, the plain gate and the price-checked rule (Holm p = 0.008, 10 of 10 seeds); recovered 63% of the oracle's saving (95% CI 48% to 79%). Against: 0.14 harmful updates per stream, no gain with wrong labels and a full start; wildlife photographs, not an inspection line. |

# A6. What the evidence supports, and what it does not

**Supported, repeatedly, on fresh seeds:**

1. Gated policies made far fewer harmful promotions than the ungated policies they were compared with
   (not zero; for example 0.006 per run in A24): on VisA with three backbones, KSDD2, MVTec AD 2,
   Real-IAD (with the A6 drift test), M2AD, CLEAR-10 and camera traps, including under 25% wrong
   labels and a faulty deployment.
2. A review threshold set by the ratio of declared prices (Chow's rule) cuts the declared cost by a
   third to two thirds against never updating without that rule, under the declared prices and a
   perfect, unlimited reviewer. Never updating with the same rule did as well or better, so the saving
   is the rule's, not the controller's, and on M2AD reviewing every item was slightly cheaper still.
3. A model fitted on a deployment's first 24 batches predicted its cost difference against the rule
   with labels over a longer run (A15: 73 of 80 deployments inside their intervals; MVTec AD 2 rank
   correlation -0.02), on re-splits of the same image collections.
4. The A25 gate promoted 20 of 760 non-improving candidates (2.6%); the pooled one-sided binomial
   upper limit is 3.8% if the candidates were independent, which they are not (they share images,
   shifts and seeds). This is a candidate-level frequency, not a deployment-level guarantee, and it
   says nothing about harm given promotion or the chance of at least one harmful promotion over a
   deployment.
5. On long real streams, drift-triggered and price-checked label buying cost far less than scheduled
   retraining (A27 to A30), while never updating stayed as cheap or cheaper.
6. A hindsight oracle (exploratory) showed updating can save 52.0 (CLEAR-10) and 93.0 (camera traps)
   per stream over never updating. Labelling only where a candidate and the deployed model disagree
   (A32) recovered 39% and 56% of that saving on fresh seeds and beat never updating, RAR and a plain
   statistical gate on both streams; a repeat on the same seeds on other machines gave the same conclusions.

**Not supported, or against the project:**

0. **The A32 method's statistics are not new.** Labelling only disagreements to compare a candidate
   with the deployed model is prior work (Kääriäinen 2005; ease.ml/ci 2019; DISCERN 2026, which the
   paper did not cite until 26 Dec 2026). What remains is the priced decision whether to buy an update
   (`docs/NOVELTY_CHECK.md`).
1. **On real shifts, never updating (with the review rule) is usually as cheap or cheaper.** The
   observed advantage is fewer harmful promotions than update-seeking policies; its value over never
   updating, which makes no harmful promotion by construction, is unresolved.
2. **Before A32, no significant win over never updating on either long real stream** (CLEAR-10,
   camera traps); A32's win rests on test labels used in earlier rounds (seeds fresh), and A33's
   unseen-stream win is on wildlife photographs, not an inspection line.
3. **Label costs dominate:** the rule that buys no labels beat every policy that buys them (A10).
4. Five declared hypotheses failed outright (A14's fix, A17, A22, A26, A30), and several stages
   held only partly (A1, A2, A4, A5, A8 to A10).

# A7. Main weaknesses an evaluator should weigh

- **No real inspection stream.** VisA and KSDD2 shifts are simulated; the real industrial shifts
  (MVTec AD 2, Real-IAD, M2AD) are single changes; the two long streams are everyday photos and
  camera-trap photos, not an inspection line. We did not find and evaluate a public long-running
  inspection stream with measured label costs.
- **Closest operational methods run late and adapted.** RAR, UPF, CARA-CT, reject-all and a plain
  statistical gate were run only in A31 and A32, each adapted to priced labels (faithfulness notes in
  `clearstream._baseline_decide`); acceptance rates were not matched.
- **Part of the first safety result comes from planted failures.** In Run 1 the two injected
  scenarios (wrong labels and a faulty deployment) account for 2.5 of the 5.2 fewer harmful updates.
- **Unrealistic review.** The review rule sends 69.0% of Real-IAD items and about 94% of M2AD items
  to people. An exploratory stress test (limited capacity, 90-95% accurate reviewers, missed defects
  priced up to 20 times) shows the rule's saving almost vanishes when only 5% of items can be reviewed.
- **Numerical reproducibility.** The same code gives slightly different per-stream costs on different
  processor families; pinning one maths routine set reduced but did not remove this, so A32 was repeated on the same seeds to check that the conclusions hold (not new evidence).
- **Simulated labels and faults.** Verified labels are replayed ground truth with a fixed delay;
  wrong labels and the faulty deployment are injected. Reviewers are assumed correct.
- **Declared, not measured, costs.** The weights (25 per harmful update, 10 per unneeded retrain,
  0.1 per label or review) are declared; their sensitivity is reported, and the review price
  changes the DINOv2 cost conclusion.
- **Seeds re-split the same images,** so intervals describe split variation, not dataset variation.
- **Adaptive sequence of stages.** Each stage was pre-registered, but the sequence of thirty
  stages was chosen after seeing earlier results. Many methods (the review variant, the
  nearest-neighbour test, the review rule, the calibrated check, the price check) were designed
  after a failure and tested only on later seeds. The whole programme is therefore exposed to a
  garden-of-forking-paths critique at the level of which questions were asked.
- **One head type** (logistic regression on frozen embeddings); no end-to-end fine-tuned detector
  in the controller, and LoRA only in A16 and A17.
- **Small real-data effects.** Where retraining helps on real shifts the gains are small (+0.021
  balanced accuracy in A21) and repaid only over long horizons.
- **Engineering scope.** CPU latency only (107 ms per image on a 2-core runner; no throughput, load or
  tail latency); no GPU serving benchmark; the release rule was added after a model failed the release
  gate; the registry demonstration seeds never promoted, so promotion and rollback are shown in tests.
- **Heavy AI assistance.** Code, tests, workflows, documents and analyses were written by an AI
  coding assistant at the student's direction; two AI reviews shaped the protocol. The student
  chose the topic, directed the work, ran the Colab reproduction and owns all submissions.

# A8. How to reproduce

Python 3.13 on Linux; about 2 GB of disk for VisA. The repository and the feature release are
public. Clone the repository (for the history, the pre-registration commits and branches), then:

1. `pip install -r requirements.lock -r requirements-torch.txt && pip install -e . --no-deps`
2. `make lint` and `pytest -q`: all checks pass.
3. `dvc repro`: downloads VisA, verifies feature checksums, regenerates `docs/RESULTS.md` with no
   change to committed results.
4. `make verify`: recomputes every analysis from the committed per-run files, regenerates the
   paper's tables, and checks every number in `docs/claims.yaml` against the result files
   (expected: "0 problem(s)").
5. Each later stage has a GitHub Actions workflow (`.github/workflows/amendmentN.yml`) that reruns
   its jobs on free runners and publishes per-job CSVs with provenance (commit, run id, data
   hashes).
6. Colab, run by the student (not an independent party): `notebooks/colab_reproduction.ipynb`
   re-extracted 1,800 of the 42,381 DINOv2 embeddings on a T4 GPU, verified the released feature
   checksums and reproduced all six v1 confirmatory differences exactly.

Real-IAD is gated: its numbers reproduce only with one's own access, through the released
workflow. The other datasets' features are rebuilt by their workflows from public data.

# A9. Files to look at first

- `docs/paper/iclr/shiftguard_fm_iclr.pdf`: the 9-page conference-format paper with appendices.
- `docs/AMENDMENT_1.md` to `docs/AMENDMENT_30.md`: each declaration, with its commit.
- `docs/RESULTS_AMENDMENT_*.md` and `results/amendment*/analysis.json`: every result.
- `docs/REVIEWER_OBJECTIONS.md`: 44 objections and their status.
- `docs/claims.yaml` and `scripts/verify_claims.py`: the number check run in CI.

\newpage

# Part B. The full evidence file

The rest of this report is the project's stage-by-stage evidence file (`docs/EVALUATOR_REPORT.md`),
with every table, declaration commit and limitation as recorded when each stage ran.
