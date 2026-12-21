# Amendment 18: label-free adaptation, gated and ungated

Declared on 21 Dec 2026, before any run on its test seeds (2000–2009). Every earlier result is kept as
reported. Free GitHub CPU runners only; no GPU hours and no new data access.

## Why

A common way to keep a foundation-model pipeline current is **label-free** adaptation: when a drift
signal fires, retrain on the model's own confident predictions on the new images (self-training; the
head-level analogue of test-time adaptation and of "selective adaptation" without labels). It needs no
labels, which is its appeal. ShiftGuard's position is the opposite: detect without labels, but promote
nothing without verified evidence. This amendment tests the two positions against each other directly.

## Design (frozen from here)

For each seed, backbone (DINOv2-S/14, CLIP ViT-B/16, SigLIP ViT-B/16) and each of the eight
pre-registered VisA shifts, from the deployed model (fitted on clean training images, calibrated on
clean images), five responses to a confirmed shift:

| Response | What it does | Verified labels |
|---|---|---|
| `no_update` | keep the deployed model | 0 |
| `selftrain` | refit on clean training images + the deployed model's confident pseudo-labels (score ≥ 0.9 → defect, ≤ 0.1 → normal) on the whole shifted stream split; deploy without checking | 0 |
| `selftrain_gated` | the same candidate, deployed only if ShiftGuard's gate passes on m = 120 randomly drawn verified shifted images, with a stricter gain requirement for label-free candidates (min gain 0.04) | 120 |
| `refit` | refit on n = 200 verified shifted images (weight 3); deploy without checking | 200 |
| `refit_gated` | ShiftGuard: the same refit through the gate (frozen settings) on the same 120 images | 320 |

Outcomes on the held-out test split under the shift: balanced accuracy (BA), defect recall; **harmful
update** = a deployed new model whose shifted BA is more than 0.01 below the old model's; **cost** =
declared prices over 1,600 later items (1 per wrong decision, 0.1 per verified label, 25 per harmful
update).

**Design on practice seeds 100–102 only** (DINOv2 and CLIP, 48 units; `results/amendment18/design/grid.csv`):
ungated self-training lowered shifted BA (0.674 against 0.701 for no update) and defect recall (0.491
against 0.631) and was harmful in 73% of units; ShiftGuard's frozen gate (min gain −0.02, tuned for
verified candidates) still let 29% harmful label-free updates through; a gain requirement of 0.04 on 120
verified images cut that to 4%. These two settings (0.04, 120) were chosen there and are frozen here.
The verified refit through the gate had 2% harmful updates and the lowest cost.

## Declared tests

Unit of analysis: the seed (mean over 3 backbones × 8 shifts), 10 seeds; Wilcoxon signed-rank,
two-sided, Holm over 5 tests (family R). Predicted directions:

1. harmful updates: `selftrain` − `no_update` **higher**;
2. shifted BA: `selftrain` − `no_update` **lower**;
3. harmful updates: `selftrain_gated` − `selftrain` **lower**;
4. cost: `refit_gated` − `selftrain_gated` **lower**;
5. cost: `refit_gated` − `no_update` **lower**.

**Supported** if all five come out in the predicted direction with Holm p < 0.05; otherwise not
supported, and each test is reported as it comes.

## What would count against us

Label-free self-training matching or beating the verified refit on cost would mean ShiftGuard's labels
are not worth their price here. The stricter label-free gate was chosen after seeing the frozen gate let
harmful label-free updates through on practice seeds; that is disclosed, and the test seeds are new.
