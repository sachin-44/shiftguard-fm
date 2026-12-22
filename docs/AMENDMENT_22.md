# Amendment 22: one gate that predicts how hard correct labels are to fit

Declared on 22 Dec 2026 (IST), before any run on its test seeds (2400–2409). Every earlier result is kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access (M2AD and Real-IAD through
the access and caches already used; aggregates only).

## Why

Two gates from Amendments 20 and 21 each win in one setting. The three-tier gate is cheapest on simulated
shifts because it skips the gate's 120 extra labels when a candidate's own labels look clean and refuses
candidates whose labels look wrong; under real shifts even correct labels look noisy, so it refuses every
candidate. The calibrated gate measures the noise estimate against the same estimate on the gate's
verified holdout, which fixes real shifts, but it always buys the holdout.

## Design (frozen from here)

The unified gate predicts the holdout's noise estimate (how hard correct labels are to fit under this
shift) from three signals that need no new labels: the deployed model's mean uncertainty
(min(p, 1 − p)) on the shifted images, the same on clean calibration images, and the noise estimate on
the clean calibration labels it already has. A linear fit on practice seeds (R² = 0.85;
`results/amendment22/design.json`) gives the prediction. For a verified candidate, with
excess = noise estimate − predicted reference:

| Excess | Action |
|---|---|
| at most **0.10** | deploy directly (no gate labels) |
| at least **0.15** | refuse (its labels are paid for; no gate labels) |
| in between | the calibrated gate (Amendment 21) |

Label-free candidates always go through the calibrated gate (identical to the full gate for them). Both
thresholds were chosen on practice seeds 100–102 (VisA DINOv2 and CLIP, 144 units; M2AD views,
M2AD illuminations, Real-IAD, 27 units) from {0, 0.05, 0.10} × {0.15, 0.20, 0.25, 0.30} by a rule fixed
before the run: the lowest mean of the VisA and real mean costs. The chosen pair is at the edge of the
grid (largest direct threshold, smallest refusal threshold); we did not widen the grid.

Practice-seed results (mean cost per unit):

| Policy | VisA | Real |
|---|---|---|
| No update | 394.6 | 568.7 |
| Gate, absolute noise check | 382.4 | 594.0 |
| Three-tier gate (A20) | 357.7 | 586.4 |
| Calibrated gate (A21) | 368.4 | 588.8 |
| **Unified gate** | **357.7** | **580.4** |

On practice seeds the unified gate sent every correctly labelled candidate direct in both settings,
refused every mislabelled VisA candidate, and sent 56% of mislabelled real-shift candidates direct (the
estimate still cannot separate correct from mislabelled labels under real shifts; Amendment 21).

Settings for the test: VisA (DINOv2, CLIP, SigLIP, eight shifts, 720 units) and real shifts (M2AD views,
M2AD illuminations, Real-IAD camera positions, DINOv2, 90 units), 200 labels, the reference model and
thresholds frozen from practice seeds.

## Declared tests

Unit: the seed, 10 seeds, mean over the setting's units; Wilcoxon signed-rank, two-sided, Holm over 4
tests (family V). Predicted directions:

1. VisA, cost: `unified` − `calibrated_gate` **lower**;
2. real, cost: `unified` − `calibrated_gate` **lower**;
3. real, cost: `unified` − `three_tier` **lower**;
4. VisA, harmful updates: `unified` − `never_gate` **lower**.

**Supported** if all four come out in the predicted direction with Holm p < 0.05; otherwise not
supported, and each test is reported as it comes.

## What would count against us, disclosed now

- On real shifts, not updating was still cheaper than every updating policy on practice seeds (568.7
  against 580.4); we report it.
- On VisA practice seeds the unified gate equalled the three-tier gate exactly and let through more
  harmful updates than the full gate (4.2% against 2.1%); we report harmful updates against every policy.
- It sends some mislabelled real-shift candidates straight to deployment; we report harm by source.
- We also report how well the reference model fits the test seeds.
