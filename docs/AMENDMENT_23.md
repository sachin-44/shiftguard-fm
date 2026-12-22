# Amendment 23: a promotion rule with a stated error guarantee

Declared on 22 Dec 2026 (IST), before any run on its test seeds (2500–2509). Every earlier result is kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access (M2AD and Real-IAD through
the access and caches already used; aggregates only).

## Why

Every gate so far (Amendments 1 to 22) promotes a candidate by tuned thresholds and heuristic checks, and
we measured how often that went wrong. None states in advance how often it may promote a candidate that
is in fact no better. A gate an operator can sign off needs that number.

## Design (frozen from here)

The **certified gate** promotes a candidate only if (a) the golden-set check passes (frozen, as before)
and (b) a one-sided lower confidence bound at level **alpha = 0.05** on its balanced-accuracy gain over
the deployed model, computed on the same 120 verified holdout images, is above zero. It uses no
label-noise estimate and no tuned threshold, and treats every candidate the same way (correct,
mislabelled or label-free training data). By construction, a candidate whose true gain is not positive
should be promoted at most 5% of the time. Two bounds (`src/shiftguard/certify.py`):

- `exact`: per class, Clopper-Pearson bounds on the share of images the candidate newly gets right and
  newly gets wrong, combined by a union bound (valid in finite samples, conservative);
- `bootstrap`: the 5% quantile of the gain over 2,000 paired, class-stratified bootstrap resamples
  (approximate).

alpha was fixed before any run. Which bound to use was decided on practice seeds 100–102 (VisA DINOv2 and
CLIP, 144 units; M2AD views, M2AD illuminations, Real-IAD, 27 units) by a rule fixed before the run: the
bootstrap bound if its promotion rate among non-improving candidates was at most alpha in both settings,
else the exact one. Practice results (`results/amendment23/design.json`):

| VisA, practice seeds | Promotions among non-improving (rate) | Harmful | Shifted BA | Cost |
|---|---|---|---|---|
| ShiftGuard gate (tuned) | 4 of 76 (5.3%) | 2.1% | 0.721 | 382.4 |
| Calibrated gate (A21) | 5 of 76 (6.6%) | 2.8% | 0.728 | 368.4 |
| Three-tier gate (A20) | 7 of 76 (9.2%) | 4.2% | 0.728 | 357.7 |
| Certified, exact | 0 of 76 (0%) | 0.0% | 0.703 | 419.8 |
| **Certified, bootstrap** | **3 of 76 (3.9%)** | **1.4%** | **0.721** | **388.3** |

On real practice seeds no candidate improved much, and both certified gates promoted none (0 of 11
non-improving). The bootstrap bound met the rule (3.9% and 0%) and is used. The exact bound almost never
promoted (cost above not updating).

Settings for the test: VisA (DINOv2, CLIP, SigLIP, eight shifts, 720 units) and real shifts (M2AD views,
M2AD illuminations, Real-IAD camera positions, DINOv2, 90 units), 200 labels.

## Declared predictions

- **Point prediction (the guarantee):** across both settings, the certified (bootstrap) gate promotes at
  most 5% of the candidates whose balanced accuracy on the held-out shifted test split is not above the
  deployed model's. Reported with its 95% Clopper-Pearson upper bound.
- **Tests** (unit: the seed, 10 seeds; Wilcoxon signed-rank, two-sided, Holm over 2; family W):
  1. VisA, harmful updates: `certified_bootstrap` − `never_gate` **lower**;
  2. VisA, shifted balanced accuracy: `certified_bootstrap` − `no_update` **higher**.

**Supported** if the point prediction holds and both tests come out as predicted with Holm p < 0.05.

## What would count against us, disclosed now

- The guarantee costs money: on VisA practice seeds the certified gate cost more than the tuned gate, the
  calibrated gate and the three-tier gate (388.3 against 382.4, 368.4 and 357.7), because it blocks some
  helpful updates. We report cost against every policy.
- The bootstrap bound is approximate; its 95% upper bound on practice seeds (8.7%, both settings pooled)
  does not rule out a rate above 5%.
- On real shifts it is likely to promote almost nothing, because updates there barely help (Amendment 21).
- The guarantee is about the holdout's population (the shifted stream); a test split drawn the same way is
  what we check it on.
