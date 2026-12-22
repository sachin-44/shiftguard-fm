# Amendment 25: showing the 5% promise, not only meeting it on average

Declared on 22 Dec 2026 (IST), before any run on its test seeds (2700–2719). Every earlier result is kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access (M2AD and Real-IAD through
the access and caches already used; aggregates only).

## Why

Amendment 23's certified gate promised to promote at most 5% of candidates that are in fact no better.
On fresh seeds it promoted 18 of 402 such candidates (4.5%), but the 95% upper bound (6.6%) did not rule
out a rate above 5%, and its bootstrap bound is only approximate. A reviewer can fairly say the promise
was met on average, not shown.

## Design (frozen from here)

Same candidates, policies, costs and settings as Amendment 23 (`src/shiftguard/certified25.py`, which is
`certified.py` re-pointed here), with two changes fixed before the test run:

1. **Nominal level 0.025** (`alpha_nominal`), half the promised 5%, as a margin for approximation.
2. **A paired, class-balanced sign-flip test** (`certify.p_value_signflip`): each holdout image's change
   in correctness (new model right minus old model right, in -1, 0, +1) is weighted so the two classes
   count equally, as balanced accuracy does; the observed gain is compared with 4,000 random sign flips
   of those changes. The gate promotes only if the golden check passes and the one-sided p-value is
   below 0.025. Its reference spread uses the uncentred second moment of the changes, which is at least
   their variance, so it errs on the side of not promoting.

Which rule to use was decided on practice seeds 100–102 (VisA, DINOv2 and CLIP, 144 units;
`results/amendment25/design.json`), all at nominal 0.025:

| VisA, practice seeds | Promotions among non-improving (rate, 95% upper) | Harmful | Shifted BA | Cost |
|---|---|---|---|---|
| ShiftGuard gate (tuned) | 4 of 76 (5.3%, 11.6%) | 2.1% | 0.721 | 382.4 |
| Certified, exact | 0 of 76 (0%, 3.9%) | 0.0% | 0.701 | 419.9 |
| Certified, bootstrap | 3 of 76 (3.9%, 9.9%) | 1.4% | 0.716 | 409.6 |
| **Certified, sign-flip** | **1 of 76 (1.3%, 6.1%)** | **0.7%** | **0.714** | **399.4** |
| No update | – | 0.0% | 0.701 | 394.6 |

Halving the bootstrap's level did not lower its rate on practice seeds (3 of 76 at both levels), so the
bootstrap was dropped. The sign-flip test had the lowest rate of the rules that still promote helpful
candidates (12.5% of candidates promoted, against 0% for the exact bound), and is used. This choice was
made after seeing the practice seeds, which is why it is tested on fresh ones. Real-shift practice
seeds were not run again: in Amendment 23 no certified rule promoted any real-shift candidate there.

Settings for the test: VisA (DINOv2, CLIP, SigLIP, eight shifts) and real shifts (M2AD views, M2AD
illuminations, Real-IAD camera positions, DINOv2), 200 labels, **20 fresh seeds** (2700–2719), twice
Amendment 23's, so the upper bound can be tight enough to decide.

## Declared predictions

- **Point prediction (the guarantee):** across both settings, among candidates whose balanced accuracy
  on the held-out shifted test split is not above the deployed model's, the sign-flip gate's promotion
  rate has a **95% Clopper-Pearson upper bound below 5%**.
- **Tests** (unit: the seed, 20 seeds; Wilcoxon signed-rank, two-sided, Holm over 2; family W):
  1. VisA, harmful updates: `certified_signflip` − `never_gate` **lower**;
  2. VisA, shifted balanced accuracy: `certified_signflip` − `no_update` **higher**.

**Supported** if the point prediction holds and both tests come out as predicted with Holm p < 0.05.
Every other policy, including the bootstrap and exact bounds, is reported in full.

## What would count against us, disclosed now

- The promise costs money. On VisA practice seeds the sign-flip gate cost more than not updating (399.4
  against 394.6) and more than the tuned gate (382.4), because it blocks many helpful updates. We report
  cost against every policy.
- "Not improving" is judged on a finite test split, so some candidates that do improve slightly are
  counted as not improving; that makes the measured rate a little worse for us, not better. We also
  report the rate among candidates that lose more than 0.01 on the test split.
- On real shifts the gate is likely to promote almost nothing, because updates there barely help
  (Amendments 20 to 23); there the promise is easy to keep and says little.
