# ShiftGuard-FM: Safe Model Updating for Foundation-Model Visual Inspection under Distribution Shift

A frozen foundation-model backbone (DINOv2-S/14) turns each product image into an embedding; a
small scikit-learn head decides *accept*, *reject* or *send to human review*. Around it sits a full
MLOps loop (DVC, MLflow, Evidently, FastAPI, Streamlit, Docker, GitHub Actions, Colab) and a
**controller** that answers the question most drift monitors skip:

> The inputs changed. Should we retrain, alert, look closer, roll back, or do nothing?

**For the course:** [project proposal](docs/PROPOSAL.md) · [related work and how we differ](docs/RELATED_WORK.md)
· [the marking criteria mapped to evidence](docs/COURSE_RUBRIC_MAP.md) · lifecycle demo with rollback and
a tamper-evident audit log: `make lifecycle` · adaptation baselines (frozen refit, LoRA, full fine-tuning,
CLIP prompts, with compute): [`docs/RESULTS_AMENDMENT_16.md`](docs/RESULTS_AMENDMENT_16.md),
[`docs/RESULTS_AMENDMENT_17.md`](docs/RESULTS_AMENDMENT_17.md).

Retraining on every drift alarm wastes effort when the change is harmless (a dimmer lamp) and can
make things worse when the new labels are bad or the new model ships broken. ShiftGuard-FM uses a
fixed, readable decision table, a promotion gate (golden set, gain, label noise, packaged-artifact
parity) and automatic rollback. Its thresholds are tuned on separate seeds and frozen, then tested
in pre-registered stages (v1 and Amendments 1 to 38), each committed before its runs and each on seeds never used before:
v1 ([`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md), seeds 300–309); Amendment 1
([`docs/AMENDMENT_1.md`](docs/AMENDMENT_1.md), after two external reviews: a priced operational
cost, label-matched baselines, seeds 400–409, a leave-one-category-out analysis and a second,
real-shift dataset, MVTec AD 2); Amendment 2 ([`docs/AMENDMENT_2.md`](docs/AMENDMENT_2.md):
a declared fix for the label cost, a second backbone, CLIP ViT-B/16, an ablation of every rule,
seeds 600–609); Amendment 3 ([`docs/AMENDMENT_3.md`](docs/AMENDMENT_3.md): a review-based fix,
`sg_review`, a third backbone, SigLIP ViT-B/16, the Drift Detection Method as an established
baseline, seeds 700–709, MVTec AD 2 seeds 510–519); Amendment 4
([`docs/AMENDMENT_4.md`](docs/AMENDMENT_4.md): transfer to a different product, KSDD2, with the
VisA thresholds frozen, seeds 800–809); Amendment 5 ([`docs/AMENDMENT_5.md`](docs/AMENDMENT_5.md):
a real camera-position change on Real-IAD, 151,050 images of 30 products, seeds 900–909);
Amendment 6 ([`docs/AMENDMENT_6.md`](docs/AMENDMENT_6.md): a nearest-neighbour drift test added to
the trigger after Amendment 5's monitor missed the camera change, chosen on VisA tuning seeds only,
re-run on all four datasets, seeds 1000–1009); and Amendment 7
([`docs/AMENDMENT_7.md`](docs/AMENDMENT_7.md): the Amendment 6 check frozen and tested on M2AD's real
camera and lighting changes, a dataset that played no part in designing it, declared before any
M2AD image was read, seeds 1100–1109); and Amendment 8
([`docs/AMENDMENT_8.md`](docs/AMENDMENT_8.md): slow and partial changes on every dataset and a
cost-aware review rule, seeds 1200–1209 on eight dataset and backbone combinations); and Amendment 9
([`docs/AMENDMENT_9.md`](docs/AMENDMENT_9.md): retraining on the items the rule sends to people, with a
cost trigger and a cost gate, seeds 1300–1309 on the same eight combinations); and Amendment 10
([`docs/AMENDMENT_10.md`](docs/AMENDMENT_10.md): a three-times-longer deployment, retraining only on
cost evidence, and the rule without bought labels, seeds 1400–1409); and Amendment 12
([`docs/AMENDMENT_12.md`](docs/AMENDMENT_12.md): a model of when retraining and labels pay, fitted on
tuning seeds and tested on fresh seeds 1500–1509 at 144 batches); and Amendment 13
([`docs/AMENDMENT_13.md`](docs/AMENDMENT_13.md): the model refitted on ten practice seeds and tested on
fresh seeds 1600–1609 at 216 batches); and Amendment 14
([`docs/AMENDMENT_14.md`](docs/AMENDMENT_14.md): a learning-curve variant of the model, fresh seeds
1700–1709); and Amendment 15 ([`docs/AMENDMENT_15.md`](docs/AMENDMENT_15.md): a per-deployment
early-warning model, fresh seeds 1800–1809 at 288 batches); and Amendments 16 and 17
([`docs/AMENDMENT_16.md`](docs/AMENDMENT_16.md), [`docs/AMENDMENT_17.md`](docs/AMENDMENT_17.md): frozen
head refit against LoRA, full fine-tuning and CLIP prompts, with compute, seeds 1900–1909); and
Amendment 18 ([`docs/AMENDMENT_18.md`](docs/AMENDMENT_18.md): label-free self-training, gated and
ungated, against verified refits, seeds 2000–2009); and Amendment 19
([`docs/AMENDMENT_19.md`](docs/AMENDMENT_19.md): a risk-tiered gate, seeds 2100–2109); and Amendment 20
([`docs/AMENDMENT_20.md`](docs/AMENDMENT_20.md): a three-tier gate, on simulated and real shifts, seeds 2200–2209); and Amendment 21
([`docs/AMENDMENT_21.md`](docs/AMENDMENT_21.md): label budgets on real shifts and a calibrated label-noise check, seeds 2300–2309); and Amendment 22
([`docs/AMENDMENT_22.md`](docs/AMENDMENT_22.md): a unified gate, seeds 2400–2409; not supported); and Amendment 23
([`docs/AMENDMENT_23.md`](docs/AMENDMENT_23.md): a gate with a stated error rate, seeds 2500–2509); and Amendment 24
([`docs/AMENDMENT_24.md`](docs/AMENDMENT_24.md): the certified gate inside the full streaming controller, seeds 2600–2609); and Amendment 25
([`docs/AMENDMENT_25.md`](docs/AMENDMENT_25.md): bounding the false-promotion rate below 5% with a sign-flip test, seeds 2700–2719); and Amendment 26
([`docs/AMENDMENT_26.md`](docs/AMENDMENT_26.md): a real ten-year stream, CLEAR-10, seeds 2800–2809; not supported); and Amendment 27
([`docs/AMENDMENT_27.md`](docs/AMENDMENT_27.md): on CLEAR-10, update only when the drift test fires, seeds 2900–2909); and Amendment 28
([`docs/AMENDMENT_28.md`](docs/AMENDMENT_28.md): the same test with CLIP features, seeds 3000–3009); and Amendment 29
([`docs/AMENDMENT_29.md`](docs/AMENDMENT_29.md): buy labels only when the predicted saving covers their price, seeds 3100–3109); and Amendment 30
([`docs/AMENDMENT_30.md`](docs/AMENDMENT_30.md): the same rules on camera traps 2008–2013, seeds 3200–3209; not supported); Amendment 31
([`docs/AMENDMENT_31.md`](docs/AMENDMENT_31.md): RAR, UPF, CARA-CT, reject-all and a plain statistical gate on the same streams; 6 of 9 held, not supported); and Amendment 32
([`docs/AMENDMENT_32.md`](docs/AMENDMENT_32.md): estimate the recoverable error before deploying, seeds 3300–3309 and 3400–3409; supported; repeated on the same seeds on other machines with the same result); and Amendment 33
([`docs/AMENDMENT_33.md`](docs/AMENDMENT_33.md): the same method, frozen, on an unseen stream, Snapshot Serengeti 2010–2015, seeds 3500–3509; supported).

**Result in brief:** ShiftGuard reliably avoids the harmful updates that "retrain on every alarm"
causes (5.2, 6.1, 5.7 and 6.8 fewer per seed in the four VisA stages with DINOv2, 7.1 and 5.7 with
CLIP, 6.6 with SigLIP, 6.7 on KSDD2; all 10 seeds every time; confirmed again on MVTec AD 2). Once
human labels are priced the original controller costs **more** than never retraining (+150 per
seed in Amendment 1, Holm p = 0.018), because rule R5 buys labels that rarely change a decision.
A first fix, a waiting period (`sg_patience`), halved that gap but never retraining stayed cheaper
(+60.9, Holm p = 0.012). The second fix, `sg_review` (R5 widens human review instead of buying
labels), was declared before its runs and tested on fresh seeds: it is cheaper than never
retraining with DINOv2 (−17.8 per seed, 9/10 seeds, p = 0.006), CLIP (−121.8), SigLIP (−107.3)
and on MVTec AD 2's real lighting changes (−21.9; all three Holm p = 0.016), keeps the safety
result and costs 243.8 less than DDM. Where it does not win, we say so: with DINOv2 it ties
widened review alone (+3.9, Holm p = 0.625), and on MVTec AD 2 widened review alone is cheaper
(905.4 against 914.4), so there the gain comes from review, not retraining; at a review price of
0.2 per item it is +10.6 more expensive than never retraining with DINOv2 (p = 0.062); on KSDD2 its cost advantage is
inconclusive (−74.9, Holm p = 0.21). On Real-IAD's real camera change the frozen drift monitor
flagged only 1.5% of post-change batches, although accuracy fell (balanced accuracy 0.749 to 0.694), so
almost nothing retrained: the safety test was inconclusive (−0.2, Holm p = 1.000) and `sg_review`
saved only 3.6 per seed against never retraining (10/10 seeds, Holm p = 0.008), the same as widened
review alone. Amendment 6 added a nearest-neighbour drift test, declared before its runs: on
Real-IAD it flagged 94.8% of post-change checks (the old rule alone 0.0%) with 0.6% false alarms
before the change. With the trigger firing, `drift_only` made 1.0 harmful update per seed and
ShiftGuard none (10/10 seeds, Holm p = 0.008), so the safety result now holds on a real camera
change; `sg_review` cost 35.4 less than never retraining (Holm p = 0.008), again identical to
widened review alone. All six declared tests on VisA, MVTec AD 2 and KSDD2 held with the new
trigger, including the KSDD2 cost saving (−80.5, Holm p = 0.012). Because that test was designed
after the Real-IAD failure, Amendment 7 froze it and tested it on M2AD, which played no part in its
design: it flagged 94.4% of post-change checks after a camera change and 96.9% after a lighting
change, with no false alarms before either (10/10 seeds each, Holm p = 0.002), and ShiftGuard again
made 1.0 fewer harmful updates per seed than `drift_only` in both (10/10, Holm p = 0.016);
`sg_review` cost 43.7 and 52.0 less than never retraining, again identical to widened review alone.
Amendment 8 added slow and partial changes and Chow's reject rule (review an item when its chance
of a wrong automatic decision exceeds the review price over the error price, 0.1): with it,
ShiftGuard (`sg_chow`) cost 34.3% to 63.0% less than never retraining on all eight dataset and
backbone combinations (10/10 seeds each, Holm p = 0.016), and under slow and partial changes it made
fewer harmful updates than retraining on every alarm wherever that did harm (five of eight, Holm
p ≤ 0.039). The saving comes from the rule, not from retraining: never retraining with the same rule
was not more expensive anywhere, and on KSDD2 the controller cost 22.4 more per seed (Holm
p = 0.016); on M2AD the rule sends 94.2% of items to people, about the cost of reviewing everything.
Amendment 9 tried to give retraining a cost role beyond the rule: candidates also learn from the
items the rule sends to review (the reviewer's label, at no extra price), a new rule retrains when
the projected cost would exceed the price of one retrain, and the gate compares costs under the rule
instead of balanced accuracy. Declared before its runs (fresh seeds 1300–1309, same eight
combinations), the result is mostly unfavourable. Over all changes, `sg_learn` was not cheaper than
never retraining with the rule on any combination (mean per-seed differences −17.3 to +23.2, all
inconclusive). Under strong shifts (heavy blur, JPEG, lens dirt) it was 21.2 cheaper per seed on
KSDD2 (10/10 seeds, Holm p = 0.039) and cheaper on 8 or 9 of 10 seeds with each VisA backbone, not
significant after correction (Holm p 0.064 to 0.195). It cost 52.7 to 266.3 less per seed than
retraining on a schedule with the same labels on all eight (10/10 seeds, Holm p = 0.039); harmful
updates against retraining on every alarm were inconclusive (Holm p ≥ 0.156). With an unneeded
retrain priced at zero (declared secondary analysis) it was cheaper than the rule with CLIP, SigLIP
and on KSDD2 (uncorrected p ≤ 0.018), so its losses come from unneeded retrains. Descriptive: the
verified labels bought for monitoring are unused by a never-retrain policy; without them the rule
alone would cost 22.3 to 61.4 per run instead of 52.3 to 91.1. Tables: [`docs/RESULTS_AMENDMENT_9.md`](docs/RESULTS_AMENDMENT_9.md).
Amendment 10 asked whether retraining pays over a longer deployment. Every earlier stream gave a
retrain at most 400 images to pay back; Amendment 10 used streams three times as long (72 batches)
and `sg_cost`, which retrains only on cost evidence, never on the accuracy alarm. Declared before
its runs (fresh seeds 1400–1409, same eight combinations): `sg_cost` cost 2.1% to 13.0% less than
never retraining with the rule on VisA with all three backbones and on KSDD2 (8 to 10 of 10 seeds,
Holm p 0.016 to 0.039), and less under strong shifts on all four (Holm p ≤ 0.035); it made fewer
unneeded retrains than `sg_learn` on seven of eight (Holm p ≤ 0.047). Against us: it cost 2.4% more
on MVTec AD 2 (0/10 seeds lower, Holm p = 0.027) and was inconclusive on Real-IAD and M2AD, where
retraining barely changed the decision errors. And the rule that buys no monitoring labels
(`static_free`) was cheaper than every policy that buys them, by 32.7% to 53.5% against the rule
with labels: the labels cost 90.0 to 90.4 per run, more than any retrain saved. Tables: [`docs/RESULTS_AMENDMENT_10.md`](docs/RESULTS_AMENDMENT_10.md).
A follow-up attempt to retrain on far fewer labels lost to the rule without labels on tuning seeds,
and was stopped before any fresh-seed run (`docs/AMENDMENT_11_DESIGN.md`); post hoc, retraining
would break even with that rule only if a label cost at most 0.034 instead of 0.1 (VisA, CLIP), and
never on the real-shift datasets.
Amendment 12 turned these results into a model an operator can check in advance. The cost difference
between two policies is modelled as linear in the batches after the change, D(L) = a + b(L − 8):
retraining beats the rule with labels beyond L* = 8 − a/b batches when b < 0, and can beat the rule
without labels only if it saves more per batch than the labels it buys (0.1 × 0.5 × 25 = 1.25).
Fitted on tuning seeds 100–102 at 24 and 72 batches, it gave break-even lengths of 19.0 to 31.6
batches on VisA and KSDD2 and per-batch savings of at most 0.54, so it predicted that `sg_cost`
never beats `static_free`. Its predictions for 144 batches were declared with 95% intervals and a
criterion (at least 13 of 16 inside, no wrong sign where an interval excludes zero). On fresh seeds
1500–1509, 15 of 16 fell inside; the miss was M2AD camera, predicted exactly zero because no tuning
seed retrained there. The model is supported. At 144 batches `sg_cost` cost 7.7% to 16.8% less than
the rule with labels on VisA with all three backbones and on KSDD2 (Holm p ≤ 0.029), and stayed far
dearer than the rule without labels. The intervals, fitted on three seeds, were wide, so this checks
direction and size, not precision. Tables: [`docs/RESULTS_AMENDMENT_12.md`](docs/RESULTS_AMENDMENT_12.md).
Amendment 13 refitted the same model on ten practice seeds (110–119, never used before), added a
declared interval floor of one chance retrain (the fix for the M2AD camera miss), and tested it at
216 batches, three times the longest fitted length, on fresh seeds 1600–1609. 14 of 16 observed
means fell inside their 95% intervals and all 12 signed predictions were right, so the declared
criterion was met. Both misses were VisA with CLIP, where retraining saved more than the linear
model predicted. `sg_cost` cost 6.8% to 16.9% less than the rule with labels on VisA with all three
backbones and on KSDD2 (Holm p ≤ 0.020), was inconclusive elsewhere, and was far dearer than the
rule without labels everywhere. Tables: [`docs/RESULTS_AMENDMENT_13.md`](docs/RESULTS_AMENDMENT_13.md).
Amendment 14 tried to fix that miss with a learning-curve term: on the practice seeds, run also at
144 batches, the saving per batch kept growing after 72 batches on every part, so the model took the
saving per batch from the latest fitted segment (72 to 144 batches). On fresh seeds 1700–1709 at 216
batches it met the same criterion (13 of 16 inside, 0 of 13 signed predictions wrong) with a lower
mean error than the linear model (18.5 against 24.8 per run), and it correctly predicted that
retraining would now also pay on MVTec AD 2's real lighting change (4.8% cheaper, Holm p = 0.016).
But it still under-predicted VisA with CLIP (−145.9 observed, −52.4 predicted), so its declared test
of fixing that miss failed. Tables: [`docs/RESULTS_AMENDMENT_14.md`](docs/RESULTS_AMENDMENT_14.md).
Amendment 15 predicted each deployment from its own first 24 batches instead of from a population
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
seeing that miss; the test seeds were new. Tables: [`docs/RESULTS_AMENDMENT_15.md`](docs/RESULTS_AMENDMENT_15.md).
Amendments 16 and 17 asked how the model should adapt once a shift is confirmed. With the same 200
labelled shifted images for every method (VisA, heavy blur and JPEG), refitting the head on frozen
DINOv2 features raised shifted balanced accuracy from 0.666 to 0.782 (10 of 10 units, Holm p =
0.008); default-recipe LoRA (0.568), full fine-tuning (0.717) and CLIP zero-shot prompts (0.587) did
worse. Because the default LoRA recipe failed to learn on several units, Amendment 17 chose recipes
on practice seeds and tested them on fresh seeds 1905–1909: tuned LoRA beat the refit by 0.026 (95%
CI 0.008 to 0.046, 8 of 10 units, Holm p = 0.098) at 694 times the training compute and a 33 times
larger registry artifact, so the declared rule that the refit is enough was not met; full fine-
tuning did not beat the refit. The refit stays ShiftGuard's default; a LoRA candidate can go through
the same gate where compute is cheap. Tables: [`docs/RESULTS_AMENDMENT_16.md`](docs/RESULTS_AMENDMENT_16.md), [`docs/RESULTS_AMENDMENT_17.md`](docs/RESULTS_AMENDMENT_17.md).
Amendment 18 tested label-free adaptation, the alternative to buying evidence: self-training on the
deployed model's own confident predictions (88% of them right). Over 240 units (fresh seeds
2000–2009, DINOv2, CLIP and SigLIP, eight shifts) it was harmful in 46.7% of them, lowered defect
recall from 0.719 to 0.591 and pushed shifted balanced accuracy below no update in 9 of 10 seeds.
Gating the same label-free candidates on 120 verified images cut harmful updates to 2.5%, and the
verified refit through ShiftGuard's gate cost 160.8 less per seed than no update; all five declared
predictions held (Holm p = 0.010). Against us, the same verified refit without the gate was cheaper
still, so the gate earns its labels on label-free, contaminated or faulty candidates, not on clean
verified ones. Tables: [`docs/RESULTS_AMENDMENT_18.md`](docs/RESULTS_AMENDMENT_18.md).
Amendment 19 answered that result: a risk-tiered gate deploys a candidate trained on verified labels
directly when the cross-validated noise estimate of its own labels is at most 0.20 (chosen on practice
seeds), and sends mislabelled and label-free candidates through the full gate. Over 720 units (fresh
seeds 2100–2109, three backbones, eight shifts; clean, 25%-mislabelled and label-free candidates) it cost
42.1 less per seed than gating every candidate and 104.4 less than gating none, with 3.1% harmful updates
against 44.2% ungated; all three declared predictions held in 10 of 10 seeds (Holm p = 0.006). Against
us: 0.6 points more harmful updates than gating every candidate (3.1% against 2.5%), and gating a
mislabelled candidate cost more than not updating at all (470.7 against 438.7).
Tables: [`docs/RESULTS_AMENDMENT_19.md`](docs/RESULTS_AMENDMENT_19.md).
Amendment 20 added a third tier: a verified candidate whose labels' noise estimate is at least 0.25
(chosen on practice seeds) is refused without buying gate labels. On fresh seeds 2200–2209 it saved 4.0
per seed against the tiered gate on simulated VisA shifts and 6.8 on real shifts (MVTec AD 2 lighting,
M2AD views and illuminations, Real-IAD camera positions), and on real shifts it cut harmful updates from
20.8% (deploying every candidate) to 1.7%; all four declared predictions held in 10 of 10 seeds (Holm p =
0.008). Against us: on real shifts no policy raised shifted balanced accuracy, not updating was cheaper
than any update (596.5 against 613.6), and the noise estimate, which reads hard data as noisy, refused
95% of correctly labelled candidates; the tiered gate never used its direct tier there.
Tables: [`docs/RESULTS_AMENDMENT_20.md`](docs/RESULTS_AMENDMENT_20.md).
Amendment 21 found why the gate blocked every real-shift update: its label-noise check read hard data as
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
Tables: [`docs/RESULTS_AMENDMENT_21.md`](docs/RESULTS_AMENDMENT_21.md).
Amendment 22 tried to combine the two: predict the calibrated check's reference from signals that need no
new labels (the deployed model's uncertainty on shifted and clean images, and the noise estimate on its
clean calibration labels), then deploy, refuse or gate on the predicted excess. On fresh seeds 2400–2409
it cost 14.8 less per seed than the calibrated gate on VisA and 6.1 less on real shifts (Holm p = 0.008),
but it was not clearly cheaper than the three-tier gate on real shifts (−2.0 per seed, 4 of 10 seeds
higher, Holm p = 0.322), so the declared hypothesis was not supported. Also against us: on VisA it
equalled the three-tier gate, on real shifts it made one harmful update (1.1%) by sending mislabelled
candidates straight to deployment, and not updating stayed cheapest there (573.8 against 589.2).
Tables: [`docs/RESULTS_AMENDMENT_22.md`](docs/RESULTS_AMENDMENT_22.md).
Amendment 23 gave the gate a stated error rate: promote only if the golden-set check passes and the 5%
quantile of the candidate's balanced-accuracy gain over 2,000 paired bootstrap resamples of the 120
verified holdout images is above zero (alpha = 0.05, fixed before any run; no label-noise estimate or
tuned threshold). On fresh seeds 2500–2509 it promoted 18 of the 402 candidates that did not improve
shifted test balanced accuracy (4.5%, 95% upper bound 6.6%), below the declared 5% on average though the bound does not exclude higher rates, and both declared
tests held (Holm p = 0.004). Against us: the upper bound does not exclude a rate above 5%; the tuned gate
promoted a similar share (4.7%) and was cheaper on VisA (429.0 against 437.9) with fewer harmful updates
(1.2% against 2.1%); and the exact-bound variant almost never promoted, costing more than not updating
(471.6 against 447.7).
Amendment 24 put the certified rule into the full streaming controller as an option (the default is
unchanged) and ran every Amendment 8 scenario on fresh seeds 2600–2609 (eight parts, 7,040 policy runs).
All three declared tests held (Holm p ≤ 0.016): the certified rule cut harmful updates per run from 0.099
to 0.047 for retraining on alarm through a gate, and from 0.017 to 0.006 for ShiftGuard (retraining on
every alarm without a gate made 0.531), at about the same cost (69.3 against 69.2 per run for
ShiftGuard). Against us: never retraining with the review rule stayed cheapest (68.6 per run), and the
certified rule blocked more candidates (0.21 against 0.12 per run), some of which would have helped.
Tables: [`docs/RESULTS_AMENDMENT_24.md`](docs/RESULTS_AMENDMENT_24.md).
Amendment 25 set out to bound the false-promotion rate below 5% rather than meet it on average: the same gate at a nominal
level of 0.025, using a paired, class-balanced sign-flip test chosen on practice seeds, on 20 fresh seeds
2700–2719 (1,620 units). It promoted 20 of the 760 candidates that did not improve shifted test balanced
accuracy (2.6%, 95% upper bound 3.8%), so the declared bound below 5% held, and both declared tests held
(Holm p < 0.001). Against us: on VisA it was barely cheaper than not updating (462.4 against 464.4) and
dearer than the tuned gate (445.4) and the three-tier gate (396.0); on real shifts it approved almost
nothing and not updating stayed cheapest (571.2 against 596.6); and the bootstrap bound at the same level
would have missed the claim (4.3%, upper bound 5.8%).
Tables: [`docs/RESULTS_AMENDMENT_25.md`](docs/RESULTS_AMENDMENT_25.md).
Amendment 26 ran ShiftGuard on a real ten-year stream: CLEAR-10, Flickr photos of 11 everyday object
classes uploaded from 2004 to 2014 (everyday photos, not an inspection line), each class against the
rest, through nine periods, on seven classes unseen in design and fresh seeds 2800–2809. Three of the
four declared tests held (Holm p = 0.008): with a small first labelled set the gate raised balanced
accuracy over not updating (0.958 against 0.949), and with 25% wrong labels it blocked every harmful
update that updating every period made (0 against 2.84 and 2.86 per stream). The fourth failed: the gate
was not clearly more accurate than updating every period (0.9579 against 0.9572, Holm p = 0.105), so the
declared hypothesis was not supported. Against us: not updating was cheapest in every condition (for
example 285.4 against 535.4 for the gate with the full start), because the frozen model barely drifted
over ten years and the labels cost more than the errors they saved; and the gate still made 0.83 harmful
updates per stream with the small start, against 1.10 for updating every period.
Tables: [`docs/RESULTS_AMENDMENT_26.md`](docs/RESULTS_AMENDMENT_26.md).
Amendment 27 kept Amendment 26's CLEAR-10 stream and bought labels only when the frozen nearest-neighbour
drift test (Amendment 6) fired on 100 unlabelled photos of the new period, then gated the candidate. On
seven unseen classes and fresh seeds 2900–2909 the test fired in 4% to 8% of periods, and all four
declared tests held (Holm p = 0.008): against scheduled retraining it cost 680.6 less per stream than
updating every period and 242.4 less than gating every period, made fewer harmful updates, and with wrong
labels it made none, while the same trigger without the gate made 0.27 to 0.43 per stream. Against us:
not updating stayed cheapest in every condition, by 3.9% to 5.3% (for example 274.7 against 261.2 with
the full start), and with the small start gating every period was more accurate (0.954 against 0.944).
Tables: [`docs/RESULTS_AMENDMENT_27.md`](docs/RESULTS_AMENDMENT_27.md).
Amendment 28 repeated Amendment 27 with frozen CLIP ViT-B/16 features in place of DINOv2, with nothing
retuned, on the seven unseen classes and fresh seeds 3000–3009. The drift test fired more often (18% to
28% of periods), and all four declared tests held again (Holm p = 0.008): ShiftGuard cost 603.8 less per
stream than updating every period and 193.1 less than gating every period, made fewer harmful updates,
and with wrong labels made none, while the same trigger without the gate made 0.97 to 1.00 per stream.
Against us: not updating was cheaper still, by a wider margin than with DINOv2 (1.2 to 1.7 times; for
example 183.8 against 109.5 with the full start), because the drift test fires more often on CLIP
features and the labels it then buys are not repaid.
Tables: [`docs/RESULTS_AMENDMENT_28.md`](docs/RESULTS_AMENDMENT_28.md).
Amendment 29 added a price check to Amendment 27's rule: when the drift test fires, a label-free estimate
of the rise in errors (average thresholded confidence on 500 unlabelled images) must cover the labels'
declared price over one period (a rise of 0.02), a threshold set by the declared prices. On the seven
unseen CLEAR-10 classes and fresh seeds 3100–3109 it bought labels in 9 of the 159 periods where the
drift test fired, cost within 1% of not updating (313.99 against 313.19 per stream, ratio 1.0025), and
both declared tests held (Holm p = 0.004): it cost 17.8 less per stream than Amendment 27's rule and
698.9 less than updating every period. Against us: it was still not cheaper than not updating, it made no
model more accurate, and on this stream it reduces to almost never updating; whether it buys labels when
a change does raise errors is not tested here, and label-free signals missed heavy blur in Amendment 10.
Tables: [`docs/RESULTS_AMENDMENT_29.md`](docs/RESULTS_AMENDMENT_29.md).
Amendment 30 repeated Amendments 27 to 29 on a second real, long-running stream: WCS camera traps (the
collection the iWildCam benchmarks are drawn from; LILA BC, CDLA-Permissive), ten labels present in
every year from 2008 to 2013, one period per year, 25,173 photos embedded with frozen DINOv2 (FMoW-Time
was planned first and dropped, unused, after its download was cut four times). Here errors do rise: new
camera sites come online every year and the price-checked rule bought labels in 279 of 1,119 periods
where the drift test fired. On seven unseen labels and fresh seeds 3200–3209 the declared hypothesis was
not supported. Three tests held (Holm p = 0.008): it cost 1,002.6 less per stream than updating every
period and 108.6 less than Amendment 27's rule, and made 2.1 fewer harmful updates under wrong labels.
With a full start and clean labels it was the cheapest policy (721.0 against 745.0 for not updating),
but that edge was not significant (7 of 10 seeds, Holm p = 0.105), and over all conditions it cost 2.3%
more than not updating (790.7 against 773.2), so the point prediction failed. Camera-trap photos are not
an inspection line.

**Can updating pay at all? (exploratory oracle, Amendments 31 and 32.)** A hindsight oracle that picks the
cheapest buy-and-deploy choices beat never updating by 52.0 per stream on CLEAR-10 and 93.0 on the camera
traps ([`docs/RESULTS_ORACLE.md`](docs/RESULTS_ORACLE.md)), almost all with clean labels and about one update
per stream; none of our earlier policies, nor RAR, UPF or CARA-CT, captured any of it
([`docs/RESULTS_AMENDMENT_31.md`](docs/RESULTS_AMENDMENT_31.md)). Amendment 32 estimates, before deploying,
how much error an update would recover: only on the images where a candidate and the deployed model
disagree can their error rates differ, so it labels up to 40 of those and bounds the recoverable error
D(2q - 1) exactly, deploying only when the bound pays for a harmful update's risk. The disagreement identity and labelling only disagreements are not new (Kääriäinen 2005;
ease.ml/ci; DISCERN, arXiv 2609.17560, certifies a given candidate this way with anytime-valid verdicts);
what is ours is deciding whether an update is worth buying at all, with labels, harm and the remaining
horizon priced together ([`docs/NOVELTY_CHECK.md`](docs/NOVELTY_CHECK.md)). On fresh seeds all seven
declared predictions held (Holm p = 0.014), and again when the test was repeated on the same seeds on other machines: it recovered 39% (CLEAR-10) and 56%
(camera traps) of the oracle's saving and cost 17.9 and 63.2 less per stream than never updating, and less
than RAR and a plain statistical gate. Against us: it made more harmful updates than never updating, it
did not help with wrong labels and a full start, the test labels had been used in earlier rounds (seeds
fresh), and reruns on different processors still differ slightly (98.3% and 82.7% of per-period costs equal
between the run and its repeat on the same seeds). Tables: [`docs/RESULTS_AMENDMENT_32.md`](docs/RESULTS_AMENDMENT_32.md).

**Unseen stream (Amendment 33).** Because Amendment 32's test labels had been used before, the method was
then run frozen on Snapshot Serengeti (LILA BC, CDLA-Permissive; 29,999 wildlife photographs, one period
per year 2010–2015), which no earlier round had touched; the labels, sample and seeds were fixed from the
metadata alone before any photograph was fetched. All four declared predictions held, in the run and in
its repeat on the same seeds (Holm p = 0.008, 10 of 10 seeds): it cost 93.4 less per stream than never
updating, less than RAR, the plain gate and the price-checked rule, and recovered 63% of the hindsight
oracle's saving. Against us: 0.14 harmful updates per stream, no gain with wrong labels and a full start,
and these are wildlife photographs, not an inspection line. Tables:
[`docs/RESULTS_AMENDMENT_33.md`](docs/RESULTS_AMENDMENT_33.md).
Tables: [`docs/RESULTS_AMENDMENT_30.md`](docs/RESULTS_AMENDMENT_30.md).
Tables: [`docs/RESULTS_AMENDMENT_23.md`](docs/RESULTS_AMENDMENT_23.md).
Full results:
[`docs/RESULTS_AMENDMENT_3.md`](docs/RESULTS_AMENDMENT_3.md),
[`docs/RESULTS_AMENDMENT_4.md`](docs/RESULTS_AMENDMENT_4.md),
[`docs/RESULTS_AMENDMENT_5.md`](docs/RESULTS_AMENDMENT_5.md),
[`docs/RESULTS_AMENDMENT_6.md`](docs/RESULTS_AMENDMENT_6.md),
[`docs/RESULTS_AMENDMENT_7.md`](docs/RESULTS_AMENDMENT_7.md),
[`docs/RESULTS_AMENDMENT_8.md`](docs/RESULTS_AMENDMENT_8.md). Every number in this README, the
paper and the reports is checked against its result file by `make verify`, which runs in CI.

**For an independent evaluator:** [`docs/EVALUATOR_REPORT.md`](docs/EVALUATOR_REPORT.md) covers the
design, what was tuned and pre-registered, both confirmatory runs, the limitations, a reproduction
checklist and where each claim lives. [`docs/REVIEW_RESPONSE.md`](docs/REVIEW_RESPONSE.md) maps
every review point to its fix. The plain-language technical report is
[`docs/paper/shiftguard_fm_technical_report.pdf`](docs/paper/shiftguard_fm_technical_report.pdf).
The paper draft in ICLR format is [`docs/paper/iclr/`](docs/paper/iclr/), and every
reason a strict reviewer could give to reject it, with how each is handled, is in
[`docs/REVIEWER_OBJECTIONS.md`](docs/REVIEWER_OBJECTIONS.md).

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
| FastAPI | `/predict` (image), `/predict/features`, `/monitor/drift`, `/controller/decide`, `/update/check` (should a retrained model replace the deployed one; [docs/UPDATE_CHECK.md](docs/UPDATE_CHECK.md)), `/model`, `/health` |
| Streamlit | Console: inspect an image, replay a scenario, see registry history and Evidently reports |
| Docker / Compose | API and console images; optional MLflow tracking server |
| GitHub Actions | CI: Ruff lint and format check, pytest, a model release gate on the golden set (validation images), Docker build with DINOv2 weights baked in, and a smoke test that sends a real image to `/predict` and checks it against the published features. Also `extract-features` (DINOv2 / ResNet18 embeddings, published as a checksummed release), `benchmark` (latency) and `screenshots` (demo images of the running services) |

## Data and splits

- **Dataset:** [VisA](https://github.com/amazon-science/spot-diff) (Visual Anomaly), categories
  `pcb1`, `cashew`, `candle`, `chewinggum`, `fryum`, `capsules`: 4,709 images, 600 of them
  defective. (`pipe_fryum` was planned but failed the leakage audit before any model was run: 384 of
  its 600 images chain into one near-duplicate group, so it was replaced by `capsules`.) Downloaded from the public AWS
  bucket by `python -m shiftguard.data`.
- **Splits per seed:** confirmatory seeds 300–309 (v1, [`docs/PREREGISTRATION.md`](docs/PREREGISTRATION.md)) and 400–409 (Amendment 1, [`docs/AMENDMENT_1.md`](docs/AMENDMENT_1.md)), each fixed before its run, and three separate tuning seeds (100–102). Seeds 0–4 and 200–204 were used during development and no longer produce any reported number. Train 40%, validation 15%, test 15%, stream 30%, stratified by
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
| R5 | Input drift (K-S on 20 embedding PCA components over a 4-batch window, Evidently's rule: p < 0.05 on ≥ 50% of columns), the review rate doubled, or degradation during cooldown | **Investigate**: keep the model, verify every image of the next three batches (two in v1; see the erratum in [AMENDMENT_1.md](docs/AMENDMENT_1.md)) |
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
| E1–E4 | Handcrafted, ResNet18 and DINOv2-S/14 features + head; Platt calibration and a review band | `train` stage |
| Tuning | Controller thresholds and the periodic baseline's interval chosen on tuning seeds 100–102 only, then frozen (`results/tuning/`) | `tune` stage |
| v1 | Pre-registered run, seeds 300–309, ten scenarios, cost without a price on labels | `results/v1/` |
| A1 confirm | Amendment 1 run, fresh seeds 400–409: primary + nine Holm-corrected secondaries, priced cost | `stream` stage, `results/stream/` |
| A1 LOCO | Leave-one-category-out: thresholds re-tuned without one category, tested on it (unit = category) | `loco` stage, `results/loco/` |
| A1 external | MVTec AD 2 (real lighting changes), seeds 500–509, thresholds frozen from VisA | `external` stage, `results/external/` |
| Ablations | No gate, no rollback, no investigate step, no abstention, naive trigger, no label check, no artifact check | `stream` stage |
| Checks | Label-quality rule at 15% / 50% flipped labels; independent domain-classifier drift check | `check`, `monitor` stages |
| Release | MLflow registry replay on the pre-registered demo seed, then the release decision | `registry` stage |

Scenarios (24 batches × 25 parts, change at batch 8): `stable`, `lighting`, `prevalence`
(defects 10% → 35%), `blur`, `contaminated` (blur + 35% flipped feedback), `failed_update`
(blur + faulty deployment), `heavy_blur`, `camera_shift`, `jpeg` and `lens_dirt`. Every policy sees
exactly the same stream.

## Headline results

**Amendments 3 to 5 (newest, fresh seeds; VisA 700–709, MVTec AD 2 510–519, KSDD2 800–809, Real-IAD
900–909):** full tables in [`docs/RESULTS_AMENDMENT_3.md`](docs/RESULTS_AMENDMENT_3.md),
[`docs/RESULTS_AMENDMENT_4.md`](docs/RESULTS_AMENDMENT_4.md) and
[`docs/RESULTS_AMENDMENT_5.md`](docs/RESULTS_AMENDMENT_5.md). One Holm family of eight for Amendment 3,
one of four each for Amendments 4 and 5; the primary is unadjusted.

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
| DINOv2, Real-IAD | Cost, sg_review − unc_review | 0.0 | [0.0, 0.0] | 0/10 | Holm 1.000 | inconclusive (identical) |
| DINOv2, Real-IAD | Harmful updates, sg_review − drift_only | −0.2 | [−0.5, 0.0] | 2/10 | Holm 1.000 | inconclusive |

`sg_review` was designed after Amendment 2 and tested only on these fresh seeds. Where it is
cheaper than never retraining with DINOv2 and on MVTec AD 2, the gain comes from widening review,
not from retraining: it ties `unc_review` with DINOv2, and `unc_review` is cheaper on MVTec AD 2.
With CLIP and SigLIP it also beats `unc_review` (post hoc, so a hypothesis for the next stage; see
`results/amendment3/posthoc.json`). On KSDD2 the two cost intervals exclude zero, driven by a few
seeds with large savings (lower on only 6/10 and 5/10), but the declared exact test is not
significant, so we report them as inconclusive. On Real-IAD the camera change barely moved the drift
statistic (mean share of drifted components 0.21 against a threshold of 0.5), so `drift_only`
retrained 0.4 times per seed and ShiftGuard never; the controller cannot react to a shift its
trigger does not see. Amendment 6 tests the fix for that (see above and
[`docs/RESULTS_AMENDMENT_6.md`](docs/RESULTS_AMENDMENT_6.md)); Amendment 5's result is kept as it was.

**Amendment 6 (nearest-neighbour drift test added to the trigger; fresh seeds 1000–1009):**
the trigger flagged 94.8% of post-change checks on Real-IAD (old rule alone 0.0%), with false
alarms before the change of 0.6% (Real-IAD), 1.2% (VisA), 4.7% (MVTec AD 2) and 3.1% (KSDD2),
all under the declared 5% limit.

| Data | Comparison | Mean / seed | 95% CI | Lower | p | Verdict |
|---|---|---|---|---|---|---|
| Real-IAD | Harmful updates, ShiftGuard − drift_only | −1.0 | [−1.0, −1.0] | 10/10 | Holm 0.008 | first better |
| Real-IAD | Cost, sg_review − static | −35.4 | [−39.4, −31.4] | 10/10 | Holm 0.008 | first better |
| Real-IAD | Cost, sg_review − unc_review | 0.0 | [0.0, 0.0] | 0/10 | Holm 1.000 | inconclusive (identical) |
| Real-IAD | Harmful updates, sg_review − drift_only | −1.0 | [−1.0, −1.0] | 10/10 | Holm 0.008 | first better |
| VisA | Harmful updates, ShiftGuard − drift_only | −6.5 | [−7.8, −5.4] | 10/10 | Holm 0.012 | first better |
| VisA | Cost, sg_review − static | −13.6 | [−19.7, −6.9] | 9/10 | Holm 0.012 | first better |
| MVTec AD 2 | Harmful updates, ShiftGuard − drift_only | −4.9 | [−5.9, −3.9] | 10/10 | Holm 0.012 | first better |
| MVTec AD 2 | Cost, sg_review − static | −51.5 | [−66.1, −37.8] | 10/10 | Holm 0.012 | first better |
| KSDD2 | Harmful updates, ShiftGuard − drift_only | −7.7 | [−8.7, −6.8] | 10/10 | Holm 0.012 | first better |
| KSDD2 | Cost, sg_review − static | −80.5 | [−123.2, −41.0] | 10/10 | Holm 0.012 | first better |

**Amendment 7 (the Amendment 6 check frozen, tested on M2AD, which played no part in its design;
fresh seeds 1100–1109):** the check flagged 94.4% of post-change checks after the camera change
(lowest seed 91.7%; old rule alone 0.0%) and 96.9% after the lighting change (lowest seed 93.8%;
old rule alone 25.0%), with 0.0% before either; declared pass mark 50%, Holm p = 0.002 for both.

| World | Comparison | Mean / seed | 95% CI | Lower | p | Verdict |
|---|---|---|---|---|---|---|
| M2AD camera | Harmful updates, ShiftGuard − drift_only | −1.0 | [−1.0, −1.0] | 10/10 | Holm 0.016 | first better |
| M2AD camera | Cost, sg_review − static | −43.7 | [−46.7, −40.3] | 10/10 | Holm 0.016 | first better |
| M2AD camera | Cost, sg_review − unc_review | 0.0 | [0.0, 0.0] | 0/10 | Holm 1.000 | inconclusive (identical) |
| M2AD camera | Harmful updates, sg_review − drift_only | −1.0 | [−1.0, −1.0] | 10/10 | Holm 0.016 | first better |
| M2AD lighting | Harmful updates, ShiftGuard − drift_only | −1.0 | [−1.0, −1.0] | 10/10 | Holm 0.016 | first better |
| M2AD lighting | Cost, sg_review − static | −52.0 | [−58.2, −46.2] | 10/10 | Holm 0.016 | first better |
| M2AD lighting | Cost, sg_review − unc_review | 0.0 | [0.0, 0.0] | 0/10 | Holm 1.000 | inconclusive (identical) |
| M2AD lighting | Harmful updates, sg_review − drift_only | −1.0 | [−1.0, −1.0] | 10/10 | Holm 0.016 | first better |

Exploratory: on the lighting change, `drift_only` cut decision errors from 847.4 to 766.5 per seed,
a gain the gated policies gave up, but its labels made it 49.8 more expensive than never retraining.

**Amendment 8 (slow and partial changes, cost-aware review; fresh seeds 1200–1209):** a slow change
shifts a share of items rising from 1/8 to all over eight batches; a partial change shifts 30% of
items. The `_chow` variants add Chow's reject rule with threshold 0.1 (review price over error price)
to every policy and to every promoted model. Cost per run (seed total over scenarios), all scenarios:

| Part | static | sg_review | static_chow | sg_chow | Saving | Reviewed by sg_chow |
|---|---|---|---|---|---|---|
| VisA, DINOv2 | 85.8 | 85.0 | 55.5 | 56.4 | 34.3% | 25.8% |
| VisA, CLIP | 142.0 | 132.2 | 72.3 | 72.0 | 49.3% | 35.2% |
| VisA, SigLIP | 122.7 | 117.5 | 66.6 | 67.9 | 44.6% | 31.6% |
| KSDD2, DINOv2 | 93.4 | 86.8 | 54.2 | 55.6 | 40.4% | 26.5% |
| MVTec AD 2 | 210.1 | 204.1 | 81.7 | 82.5 | 60.8% | 40.2% |
| Real-IAD | 174.0 | 165.8 | 82.3 | 82.3 | 52.7% | 69.0% |
| M2AD camera | 244.4 | 234.6 | 91.1 | 91.1 | 62.7% | 94.2% |
| M2AD lighting | 243.4 | 230.4 | 90.0 | 90.0 | 63.0% | 93.8% |

Declared families: E (cost, `sg_chow` − `static`) first better on all eight, 10/10 seeds, Holm
p = 0.016. F (slow and partial changes only): cost lower on all eight (Holm p = 0.031); harmful
updates 1.4 to 3.2 fewer per seed than `drift_only_chow` on VisA with all three backbones, KSDD2 and
MVTec AD 2 (Holm p ≤ 0.039), inconclusive on Real-IAD and M2AD, where `drift_only_chow` made no
harmful update under these changes. G (cost, `sg_chow` − `static_chow`, two-sided): inconclusive on
seven, identical on every seed on Real-IAD and M2AD, and on KSDD2 the controller cost 22.4 more
(0/10 seeds lower, Holm p = 0.016). Exploratory, added after the first M2AD jobs: with a review
priced at 0.3 (threshold 0.3) the saving shrank to 13.3% to 41.2% on four combinations, the rule
reviewed 55.3% of M2AD items, and the rule alone beat the controller by 21.1 to 82.1 per seed on
three of the four. The frozen drift check flagged 56.0% to 82.5% of checks after a
slow change and 18.1% to 75.8% after a partial one, and at most 3.0% before any change. Reviewing
every item would cost 89.8 per run on M2AD, slightly less than `sg_chow`. Full tables:
[`docs/RESULTS_AMENDMENT_8.md`](docs/RESULTS_AMENDMENT_8.md).


**Amendment 2 (fresh seeds 600–609):** full tables in
[`docs/RESULTS_AMENDMENT_2.md`](docs/RESULTS_AMENDMENT_2.md).

| Comparison (DINOv2) | Mean difference | 95% interval | Seeds lower | p | Verdict |
|---|---|---|---|---|---|
| **Primary:** cost, sg_patience − ShiftGuard | **−65.0** | [−73.0, −57.0] | 10/10 | 0.002 | **sg_patience better** |
| Cost, sg_patience − static | +60.9 | [+49.5, +72.6] | 0/10 | Holm 0.012 | sg_patience worse |
| Cost, sg_patience − wider human review | +83.0 | [+72.8, +92.3] | 0/10 | Holm 0.012 | sg_patience worse |
| Cost, sg_patience − sg_budget | +22.8 | [+0.2, +44.3] | 4/10 | Holm 0.180 | inconclusive |
| Harmful updates, sg_patience − drift-only | −5.8 | [−6.7, −4.7] | 10/10 | Holm 0.012 | sg_patience better |
| Harmful updates, sg_patience − ShiftGuard (declared margin 0.5) | −0.1 | [−0.3, 0.0] | 1/10 | Holm 1.000 | safety kept |
| Errors, sg_patience − static | −15.1 | [−26.0, −5.7] | 8/10 | Holm 0.047 | sg_patience better |
| Replication: harmful updates, ShiftGuard − drift-only | −5.7 | [−6.5, −4.7] | 10/10 | 0.002 | ShiftGuard better |

With labels and reviews free, sg_patience − static is −10.1 (p 0.016), so the remaining gap is the
price of the labels behind the fewer errors. Ablations (exploratory): removing the investigate rule
saves 135 per seed, removing human review costs 140; removing the gate changes little because the
cautious retraining trigger rarely asks for a promotion, while the same gate behind "retrain on
every alarm" removes 5.2 of its 6.0 harmful updates per seed (post hoc).

| Comparison (CLIP ViT-B/16, Holm over 4) | Mean difference | 95% interval | Seeds lower | p | Verdict |
|---|---|---|---|---|---|
| Harmful updates, ShiftGuard − drift-only | −7.1 | [−8.3, −5.8] | 10/10 | 0.008 | ShiftGuard better |
| Cost, ShiftGuard − static | +123.5 | [+87.7, +157.2] | 0/10 | 0.008 | ShiftGuard worse |
| Cost, sg_patience − ShiftGuard | −97.9 | [−134.1, −70.0] | 10/10 | 0.008 | sg_patience better |
| Cost, sg_patience − static | +25.5 | [−14.8, +62.7] | 2/10 | 0.250 | inconclusive |

With CLIP the lowest mean cost was gated retraining (drift_gate, 1,477.8 vs static 1,525.5; post hoc,
p 0.25, not significant), and removing the gate from ShiftGuard added 1.1 harmful updates per seed.

**Amendment 1 and v1 (earlier stages, still reported unchanged):**

All numbers come from [`docs/RESULTS.md`](docs/RESULTS.md), which the `report` stage generates
from `results/` (Amendment 1 numbers from `results/amendment1/analysis.json`). Per seed, each
metric is summed over the ten scenarios; differences are paired over seeds; exact sign-flip test,
95% bootstrap interval; secondaries Holm-corrected as one family; negative favours the first policy.

**Operational cost** (Amendment 1, declared before the run) = decision errors + 25 × harmful
updates + 10 × unneeded retrains + 0.1 × each verified label bought + 0.1 × each image sent to
human review.

**Amendment 1, fresh seeds 400–409 (confirmatory)**

| Comparison | Mean difference | 95% interval | Seeds lower | Holm p | Verdict |
|---|---|---|---|---|---|
| **Primary:** harmful updates, ShiftGuard − drift-only | **−6.1** | [−7.0, −5.4] | 10/10 | p = 0.002 | **ShiftGuard better** |
| Cost, ShiftGuard − static | +150.0 | [+132.2, +167.2] | 0/10 | 0.018 | ShiftGuard worse |
| Cost, ShiftGuard − periodic (same labels) | −109.2 | [−150.3, −71.6] | 10/10 | 0.018 | ShiftGuard better |
| Cost, ShiftGuard − drift + gate (same labels) | −90.0 | [−171.3, −10.6] | 8/10 | 0.205 | inconclusive |
| Cost, ShiftGuard − shadow deployment (same labels) | −39.9 | [−84.9, +3.0] | 6/10 | 0.246 | inconclusive |
| Cost, ShiftGuard − wider human review | +172.1 | [+152.9, +192.3] | 0/10 | 0.018 | ShiftGuard worse |
| Cost, sg_budget − ShiftGuard | −111.3 | [−134.4, −88.6] | 10/10 | 0.018 | sg_budget better |
| Cost, sg_budget − static | +38.7 | [+28.9, +47.7] | 0/10 | 0.018 | sg_budget worse |
| Errors, ShiftGuard − static | −4.9 | [−15.2, +3.1] | 2/10 | 0.500 | inconclusive |
| Harmful updates, ShiftGuard − drift + gate (same labels) | −1.0 | [−1.5, −0.5] | 7/10 | 0.062 | inconclusive |

Mean per seed: static 927 cost (569 errors, 3,005 labels), ShiftGuard 1,077 (564 errors, 0.2
harmful updates, 4,474 labels), sg_budget 966, wider human review 905 (518 errors, 866 reviews vs
577), drift-only 1,219 (6.3 harmful updates). Only wider human review is on the Pareto front. With
labels and reviews free, ShiftGuard − static is +3.1 (p = 0.69): the gap is the labels.

**Second dataset, MVTec AD 2 (real lighting changes), seeds 500–509:** harmful updates,
ShiftGuard − drift-only −4.3 (Holm p 0.006, ShiftGuard better); cost, ShiftGuard − static +43.5
(Holm p 0.006, worse); cost, sg_budget − static +21.6 (Holm p 0.016, worse). Only 65% of stream
images are distinct there, so seeds overlap more.

**Leave one category out (unit = category, n = 6):** ShiftGuard had 8.2 fewer harmful updates
than drift-only in all 6 categories (p 0.031) and cost more than static in 5 of 6 (+123). With six
units the smallest possible Holm p is 0.094, so no LOCO comparison can be confirmed; this was a
design error in the amendment and is reported as such.

**First pre-registered run (v1, seeds 300–309, labels not priced):** harmful updates, ShiftGuard −
drift-only −5.2 [−6.2, −4.2], p 0.002; errors vs static −26.6 (Holm p 0.10, inconclusive); cost vs
static −3.1 (p 0.90). These stay reported; Amendment 1 did not replace them.

**Where the extra cost comes from** (exploratory, `scripts/diagnostics.py`,
`results/diagnostics/diagnostics.json`, read from the committed confirmatory runs, nothing refit):
of ShiftGuard's +150 over static, about +147 is verified labels. Under persistent shifts the
controller's "investigate" rule fires in 79–90% of post-change batches, yet it promotes only
at most 0.7 models per run. On the same streams retraining on every alarm makes 36.7 fewer errors than
static under lens dirt (9/10 seeds, p 0.004) and 17.5 fewer under heavy blur (p 0.047), so there
was gain on the table that ShiftGuard's frozen accuracy-drop threshold (0.20) did not take.

**Offline (test split, balanced accuracy, mean over the 10 v1 seeds)**

| Backbone | Clean (AUROC) | Clean | Lighting | Blur | Heavy blur | Noise | Camera shift | JPEG | Lens dirt |
|---|---|---|---|---|---|---|---|---|---|
| Handcrafted (E1) | 0.845 | 0.760 | 0.760 | 0.599 | 0.527 | 0.660 | 0.655 | 0.539 | 0.735 |
| ResNet18, ImageNet (E2) | 0.905 | 0.832 | 0.793 | 0.635 | 0.565 | 0.680 | 0.750 | 0.519 | 0.717 |
| **DINOv2-S/14 (E3)** | **0.957** | **0.884** | **0.882** | **0.836** | **0.723** | **0.723** | **0.817** | **0.639** | **0.752** |

**Which model ships.** The registry replay runs on the pre-registered demo seed (400; no seed had
a promotion, so the rule fell back to the first seed). That seed's model fails the release gate:
recall 0.762 on its golden set, under the 0.80 floor. The release rule, added afterwards and
labelled post hoc in `results/release.json` and [`docs/RELEASE.md`](docs/RELEASE.md), keeps the
previous release instead: the initial model of seed 300 (recall 0.857, AUROC 0.975), rebuilt with
the Amendment 1 golden set. That is the model in `models/champion.joblib` and the one CI checks.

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
Registry history from the `registry` stage (failed_update): ShiftGuard made no promotion on the demo seed, so v1 stays champion. (Screenshot taken on the v1 demo seed 300; the Amendment 1 replay on seed 400 gives the same history.)

![Evidently report in the console](docs/images/console_monitoring.png)
An Evidently drift report for blur: all 20 PCA columns drift.

![MLflow runs](docs/images/mlflow_runs.png)
MLflow runs of the offline experiments for the confirmatory seeds (60 runs).

![MLflow Model Registry](docs/images/mlflow_registry.png)
The MLflow Model Registry: `shiftguard-head` v1 with the `champion` alias. No `previous` alias exists
here, because ShiftGuard promoted no candidate on the pre-declared demo seed (300 in v1, 400 in Amendment 1).
Promotion, `previous` and rollback are exercised by `tests/test_registry.py` on a temporary MLflow
store, and the registry state is exported to `results/registry_snapshot.json`.

## Reproduce

Python 3.13 on Linux. Every package is pinned: `requirements.lock` is the full environment the
results were produced with, `requirements.txt` the direct dependencies, `requirements-torch.txt`
CPU PyTorch.

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.lock -r requirements-torch.txt && pip install -e . --no-deps

dvc repro            # download VisA (1.9 GB) → splits + leakage audit → fetch DINOv2/ResNet18 features
                     # (checksummed) + handcrafted features → offline experiments → tuning (tuning seeds)
                     # → label-rule check → confirmatory replay (seeds 300-309) → registry → monitoring → tables
pytest -q            # 79 test functions: data, shifts, model, controller, drift, simulation, statistics, registry, API, amendments
make lint            # ruff check + ruff format --check (same as CI)
make gate            # release gate on the golden set (same check CI runs)
make mlflow          # browse runs and the model registry at http://localhost:5000
make lifecycle       # needs data/processed and data/features first (dvc repro, or the release files)
```

**Lifecycle demo, recorded run (seed 402).** In the `lens_dirt` stream the rule R1 rolled v2 back to v1
at batch 19 on about 50 checked images with about 6 defects, but v2 was the better model on the hidden
test images (balanced accuracy 0.808 against 0.753): that rollback was a false alarm, and the demo shows
the mechanism, not a correct decision.

**DINOv2 and ResNet18 features.** Embedding 4,709 images under 9 shifts is too slow for a laptop
CPU, so the `extract-features` GitHub Actions workflow does it once (CPU runners, DINOv2 pinned to
one commit of `facebookresearch/dinov2`) and publishes the files twice: as the immutable release
`features-v2` (with `SHA256SUMS` and `provenance.json`: DINOv2 commit, weight checksums, PyTorch
version) and on the `features` branch. The repository and release are public, so no token is
needed: the `fetch_features` stage downloads the release (or, if GitHub's API cannot be reached,
joins the parts on the `features` branch through git), checks each file against the SHA-256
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

- **The large Amendment 8 saving is a classic rule's, not the controller's.** Chow's reject rule,
  with its threshold fixed by the declared prices, cut cost by 34.3% to 63.0% on every combination,
  but never retraining with the same rule was not significantly more expensive anywhere, and was
  cheaper on KSDD2. On weak heads
  (Real-IAD, M2AD) the rule sends 69.0% to 94.2% of items to people, close to reviewing everything,
  and it relies on calibrated probabilities. The rule was chosen after a diagnosis on tuning seeds.
  Amendment 9's retraining on reviewed items beat the rule alone only under strong shifts, and
  significantly only on KSDD2; over all changes it never did. Over a three-times-longer deployment
  (Amendment 10) cost-triggered retraining beat the rule on VisA and KSDD2 but not on MVTec AD 2,
  Real-IAD or M2AD, and the rule without bought labels was cheaper than every policy that buys them.
- **The original controller loses on cost; the review-based fix wins only partly.** With labels
  priced, never retraining beats ShiftGuard on cost in every stage. `sg_review` is cheaper than
  never retraining on fresh seeds with all three backbones and on MVTec AD 2, but it was designed
  after seeing earlier results, its gain with DINOv2 and on MVTec AD 2 comes from widened review
  rather than retraining, it depends on the price of review, on KSDD2 it was inconclusive in
  Amendment 4 (significant in Amendment 6), and on Real-IAD its saving (3.6 per seed, 35.4 with the
  new drift test) and on M2AD (43.7 and 52.0) equals widened review alone. No retraining policy
  repaired the Real-IAD camera change.
- **Five datasets, each resplit.** Seeds re-split the same 4,709 VisA images (and MVTec AD 2's,
  KSDD2's, Real-IAD's and M2AD's images), so seeds are not independent samples of the population. LOCO uses category as the unit,
  and with six categories it cannot reach significance after correction.
- **Most shifts are synthetic, and no production stream exists.** Only MVTec AD 2's lighting
  changes, Real-IAD's camera positions and M2AD's views and lightings are real; blur, JPEG, lens dirt and camera shift are image
  transforms. No months-long production stream with real label costs is public.
- **The controller depends on its drift trigger.** On Real-IAD the camera change cost 5.5 points of
  balanced accuracy, but the frozen drift threshold (not re-tuned, by design) rarely fired, so no
  drift-triggered policy reacted. The nearest-neighbour test of Amendment 6 does fire. It was
  designed after seeing that failure (on VisA tuning seeds only), so Amendment 7 froze it and tested
  it on M2AD, which played no part in its design: it caught a camera change and a lighting change
  there on every seed with no false alarms. Amendment 8 added slow and partial changes, which it
  flags less often; on VisA and KSDD2 these are mixtures of synthetic edits, and on the real datasets
  they mix images of two conditions rather than record a slowly changing line. Real-IAD is also research-only and gated: its images and features
  are not in this repository; its results reproduce with one's own access through
  `.github/workflows/amendment5.yml` and `.github/workflows/amendment6.yml`.
- **Verified labels are replayed ground truth**, not a live QA station; contamination and the
  faulty deployment are simulated.
- **The release rule is post hoc.** It was added on 16 Dec 2026 after the seed-400 model failed the
  gate; both gate results are kept in `results/release.json`.
- **The release gate is a regression guard, not an estimate.** It runs on the golden-gate half of
  validation (about 350 images); the accuracy estimates are the test-split results.
- **Three backbones, one head type.** DINOv2-S/14, CLIP ViT-B/16 and SigLIP ViT-B/16. Whether
  retraining adds anything beyond widened review differs between them, so other backbones may
  differ again.
- **Stream sampling.** Batches are drawn with replacement from the stream split, so the same image
  can appear more than once in a 600-part stream.
- **Latency.** 107 ms per image for DINOv2-S/14 plus 0.23 ms for the head on the 2-core GitHub
  Actions runner, batch size 1 (`results/latency_runner.json`).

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
  report.py                    results tables (docs/RESULTS.md)
  analysis.py                  Amendment 1 confirmatory, LOCO and external analysis
  amendment2.py, amendment3.py, amendment4.py   analyses of Amendments 2–4 (declared families)
  mvtec2.py, ksdd2.py          external datasets: MVTec AD 2 (real lighting), KSDD2 (new product)
  realiad.py                   Real-IAD (real camera positions; gated, downloaded with HF_TOKEN)
  m2ad.py                      M2AD (real camera views and lightings; public, read in CI only)
  amendment7.py                Amendment 7 analysis (frozen drift check on M2AD)
  amendment8.py                Amendment 8 runs and analysis (slow/partial changes, cost-aware review)
  amendment9.py                Amendment 9 runs and analysis (retraining on reviewed items)
  amendment10.py               Amendment 10 runs and analysis (long deployment, label-free rule)
  amendment12.py               Amendment 12 model of when retraining pays: fit and fresh-seed test
  amendment13.py               Amendment 13: the model refitted on ten practice seeds, tested at 216 batches
  amendment14.py               Amendment 14: the learning-curve variant of the model
  amendment15.py               Amendment 15: the per-deployment early-warning model
  adaptation.py                Amendments 16-17: frozen refit vs LoRA vs full fine-tuning vs CLIP prompts
  lifecycle.py                 one-command lifecycle demo with a hash-chained audit log
  selfadapt.py                 Amendment 18: label-free self-training, gated and ungated
  tiered.py                    Amendment 19: risk-tiered gate (gate only risky candidates)
  tiered3.py                   Amendment 20: three-tier gate, simulated and real shifts
  budget.py                    Amendment 21: label budgets on real shifts, calibrated label-noise check
  unified.py                   Amendment 22: unified gate with a predicted noise reference
  certify.py, certified.py     Amendment 23: certified gate (lower confidence bound on the gain)
  streamgate.py                Amendment 24: the certified gate inside the streaming controller
  certified25.py               Amendment 25: the sign-flip certified gate at nominal 0.025
  clear10.py, clearstream.py   Amendment 26: CLEAR-10 features and its ten-year stream
  clearstream27.py             Amendment 27: update only when the drift test fires, on CLEAR-10
  clearstream28.py             Amendment 28: the same test with CLIP features
  clearstream29.py             Amendment 29: the cost-aware trigger
  wcs.py, clearstream30.py     Amendment 30: WCS camera-trap features and the same rules on them
  api.py                       FastAPI service
app/streamlit_app.py           console
notebooks/                     Colab reproduction (release download, GPU re-extraction check, full rerun)
                               and the executed copy from a T4 run
scripts/                       Docker smoke test, DINOv2 consistency check, demo screenshots,
                               merge_runs.py (merge CI runs), diagnostics.py (exploratory cost split)
                               verify_all.sh + verify_claims.py (make verify: recompute every analysis,
                               check every number in docs/claims.yaml against its result file)
.github/workflows/             ci.yml, features.yml + publish-features.yml (embeddings release),
                               benchmark.yml (latency), screenshots.yml (demo images)
tests/                         pytest suite
docs/PREREGISTRATION.md        v1 confirmatory protocol, committed before the run
docs/AMENDMENT_1.md            Amendment 1 protocol, committed before its runs
docs/AMENDMENT_2.md … _4.md    Amendments 2–4, each committed before its runs; results in docs/RESULTS_AMENDMENT_*.md
docs/REVIEWER_OBJECTIONS.md    every rejection reason we could find, and how each is handled
docs/claims.yaml               every headline number and the result file it comes from
docs/RELEASE.md                which model ships and why (post-hoc release rule)
docs/REVIEW_RESPONSE.md        review points, fixes and where to check them
docs/paper/                    plain-language technical report (LaTeX + PDF), tables, figures
docs/paper/iclr/               paper draft in ICLR 2027 workshop format (tables generated from results)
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
- **CLIP ViT-B/16** weights (OpenAI), MIT License, loaded through **open_clip** (MIT License).
- **SigLIP ViT-B/16** weights (Google, released with `google-research/big_vision`, Apache License
  2.0; open_clip name `ViT-B-16-SigLIP`, weights `webli`). Zhai et al., *Sigmoid Loss for Language
  Image Pre-Training*, ICCV 2023.
- **MVTec AD 2** (MVTec Software GmbH), CC BY-NC-SA 4.0, non-commercial use. Heckler-Kram et al.,
  IJCV 2026. Only embeddings and results derived from it are in this repository.
- **KSDD2** (ViCoS, University of Ljubljana), CC BY-NC-SA 4.0, non-commercial use. Božič, Tabernik
  and Skočaj, *Mixed supervision for surface-defect detection*, Computers in Industry, 2021.
- **Real-IAD** (Hugging Face `Real-IAD/Real-IAD`), CC BY-NC-SA 4.0, research only, gated. Wang et al.,
  *Real-IAD: A Real-World Multi-View Dataset for Benchmarking Versatile Industrial Anomaly Detection*,
  CVPR 2024. Nothing derived from it but aggregate results is in this repository.
- **M2AD** (Hugging Face `ChengYuQi99/M2AD`, revision `05abc5d`), Apache-2.0 per its dataset card.
  Cao et al., *Visual Anomaly Detection under Complex View-Illumination Interplay: A Large-Scale
  Benchmark*, arXiv:2505.10996, 2025. Only aggregate results are in this repository.
- **CLEAR-10** (Lin et al., NeurIPS 2021 Datasets and Benchmarks; Hugging Face
  `elvishelvis6/CLEAR-Continual_Learning_Benchmark`), CC BY 4.0. The branch `clear10-features` holds
  embeddings computed from its photographs and the photograph numbers, shared under the same licence;
  no photograph is in this repository.
- **WCS Camera Traps** (Wildlife Conservation Society, hosted by LILA BC; the source of the iWildCam
  benchmarks, Beery et al., 2020), Community Data License Agreement, permissive variant 1.0. Only
  results are in this repository.
- **CaMiT** (Lin et al., *CaMiT: A Time-Aware Car Model Dataset for Classification and Generation*,
  arXiv:2510.17626, 2025; Hugging Face `fredericlin/CaMiT-embeddings`), CC BY-NC-SA 4.0, non-commercial use. The
  branch `camit-features` holds the authors' DINOv2 ViT-S embeddings, converted to half precision and
  split by year; they are shared under the same licence. No photograph is in this repository.
- **Snapshot Serengeti** (Swanson et al., *Snapshot Serengeti, high-frequency annotated camera trap
  images of 40 mammalian species in an African savanna*, Scientific Data 2, 150026, 2015; hosted by
  LILA BC), Community Data License Agreement, permissive variant. Only results are in this repository.
- **FMoW-Time** (Christie et al., *Functional Map of the World*, CVPR 2018; the WILDS version), Functional
  Map of the World Challenge Public License. Only results are in this repository.
- **American Community Survey** public-use microdata (US Census Bureau, one-year person files for
  California). Source: U.S. Census Bureau, American Community Survey. Only results are in this
  repository; the data are not used to identify any person.
- **arXiv metadata** (snapshot on Hugging Face, `librarian-bots/arxiv-metadata-snapshot`, CC0 1.0). Only
  results are in this repository.
