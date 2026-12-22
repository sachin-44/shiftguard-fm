# Amendment 21: how much evidence a real shift needs, and a label-noise check calibrated to the shift

Declared on 22 Dec 2026 (IST), before any run on its test seeds (2300–2309). Every earlier result is kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access (M2AD and Real-IAD through
the access and caches already used; aggregates only).

## Why

Amendment 20 found, against us, that on real shifts no policy raised shifted balanced accuracy and not
updating was cheapest. Two questions follow: is that the shift or the label budget (200 images)? And why
did ShiftGuard's own gate block every real-shift candidate?

## What the practice seeds showed (seeds 100–102 only; `results/amendment21/design/`)

- **Budget.** On M2AD views, M2AD illuminations and Real-IAD camera positions (DINOv2), a refit on correctly
  labelled shifted images raised shifted balanced accuracy by +0.005 with 200 labels, +0.008 with 1,000
  and +0.020 with 4,000, and was never harmful. Buying the labels paid back only after about 2,200, 7,500
  and 14,800 later items, beyond the declared 1,600-item horizon.
- **The gate's label-noise check confuses hard data with wrong labels.** The gate refuses a candidate whose
  cross-validated label-noise estimate exceeds 0.1. Under a real shift, correct labels are hard to fit
  (estimate 0.33), so the gate blocked every candidate, including every helpful one. Removing the check
  let them through, but on VisA it also let 10.4% harmful mislabelled candidates through (0% with it).
- **A calibrated check.** The gate already buys 120 verified holdout images. Running the same estimator on
  those correct labels says how hard correct labels are to fit under this shift. Checking the *excess*
  (candidate's estimate minus the holdout's), against the same frozen 0.1, needs no new labels and no new
  threshold. On VisA practice seeds the excess was at most 0.072 for correct labels and at least 0.137
  for mislabelled ones; it blocked every mislabelled candidate, let correct ones through, and cost 368.4
  against 382.4 for the absolute check (harmful 2.8% against 2.1%). On real shifts it let the helpful
  updates through with no harmful one.

## Design (frozen from here)

All Amendment 20 policies and settings unchanged, plus two gate variants for verified candidates
(label-free candidates are gated exactly as before):

| Policy | Rule |
|---|---|
| `gain_gate` | ShiftGuard's gate without its label-noise check (golden set and holdout gain only) |
| `calibrated_gate` | ShiftGuard's gate with the label-noise check applied to the excess over the gate holdout's own estimate, threshold 0.1 (frozen) |

Settings: **simulated shifts** (VisA, DINOv2, CLIP, SigLIP, eight shifts, 200 labels, 720 units); **real
shifts** (M2AD views, M2AD illuminations, Real-IAD camera positions; DINOv2; 200, 1,000 and 4,000
labels, 270 units). MVTec AD 2 is left out: it has fewer than 200 shifted stream images per seed.

## Declared tests

Unit: the seed, 10 seeds, mean over the setting's units of the named source; Wilcoxon signed-rank,
two-sided, Holm over 5 tests (family U). Predicted directions:

1. simulated, all sources, cost: `calibrated_gate` − `always_gate` **lower**;
2. simulated, mislabelled candidates, harmful updates: `calibrated_gate` − `gain_gate` **lower**;
3. real, correct labels, 4,000 labels, shifted BA: `calibrated_gate` − `always_gate` **higher**;
4. real, correct labels, shifted BA of deploying: 4,000 labels − 200 labels **higher**;
5. real, all sources, 4,000 labels, harmful updates: `calibrated_gate` − `never_gate` **lower**.

**Supported** if all five come out in the predicted direction with Holm p < 0.05; otherwise not
supported, and each test is reported as it comes.

## What would count against us, disclosed now

- On real shifts, buying labels did not pay within the declared 1,600-item horizon at any budget on practice
  seeds; we report cost and the break-even deployment length for each budget as they come.
- On real shifts the calibrated check does not separate correct from 25%-mislabelled labels (practice excess
  about 0.08 for mislabelled, under the 0.1 threshold); it lets them through and relies on the holdout gain
  check, which here found them harmless. We report harmful updates by source.
- On VisA practice seeds the calibrated check let through slightly more harmful updates than the absolute
  check (2.8% against 2.1%), from correctly labelled candidates it no longer blocks.
- The calibrated check was designed after seeing the absolute check fail on real-shift practice seeds;
  its threshold is the frozen 0.1, and the test seeds are new.
