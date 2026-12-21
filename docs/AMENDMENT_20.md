# Amendment 20: a three-tier gate, and the tiered gate on real shifts

Declared on 22 Dec 2026 (IST), before any run on its test seeds (2200–2209). Every earlier result is kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access (Real-IAD and M2AD
through the access and caches already used in Amendments 5, 7 and 15; aggregates only).

## Why

Amendment 19's tiered gate left two things open. **Against us**, gating a candidate trained on clearly
wrong labels cost more than not updating at all (470.7 against 438.7): the gate bought 120 labels to
reject a model whose own labels already looked wrong. And the tiered gate was tested on simulated VisA
shifts only.

## Design (frozen from here)

Same three candidate sources (clean verified labels; the same labels flipped with probability 0.25;
label-free pseudo-labels) and the same costs and harm definition as Amendment 19. Five policies:
`no_update`, `never_gate`, `always_gate`, `tiered` (Amendment 19, tau = 0.20, frozen), and the new

| Policy | Rule |
|---|---|
| `three_tier` | a verified candidate whose cross-validated noise estimate on its own labels is **at least r = 0.25** is refused outright (its labels are paid for; no gate labels are bought; the deployed model stays); at most 0.20 it is deployed directly; in between, and for every label-free candidate, the full gate (120 verified images) decides |

Two settings:

- **Simulated shifts:** VisA, DINOv2, CLIP and SigLIP, the eight pre-registered shifts, 720 units.
- **Real shifts (DINOv2):** MVTec AD 2 (lighting), M2AD views and M2AD illuminations (frozen worlds of
  Amendment 7), Real-IAD camera positions (Amendment 5). Reference condition for training, calibration
  and the golden set; candidates are built from, and tested on, photographs under the changed
  condition. 120 units.

**Design on practice seeds 100–102 only.** r was chosen on VisA (DINOv2 and CLIP, 144 units) from
{0.25, 0.30, 0.35, 0.40} by a rule fixed before the run (the highest value among those with the lowest
mean cost); 0.25 was the only lowest-cost value:

| Policy | Shifted BA | Harmful | Labels | Cost |
|---|---|---|---|---|
| always_gate | 0.721 | 2.1% | 253 | 382.4 |
| tiered (A19) | 0.728 | 4.2% | 213 | 361.7 |
| three_tier, r 0.25 | 0.728 | 4.2% | 173 | 357.7 |
| three_tier, r 0.30 | 0.728 | 4.2% | 179 | 358.3 |
| three_tier, r 0.35 | 0.728 | 4.2% | 193 | 359.7 |
| three_tier, r 0.40 | 0.728 | 4.2% | 208 | 361.1 |

At r = 0.25 every mislabelled VisA candidate was refused and no clean one.

MVTec AD 2 practice seeds 100–102 were run only to check the code on a real shift, and we report what we
saw because it changed the declared tests: **on a real shift the noise estimate does not separate clean
from mislabelled candidates.** Clean candidates scored 0.31 to 0.41 (mislabelled 0.47 to 0.51): the
estimate measures how hard the labels are to fit, and a weak model under a real lighting change finds
even correct labels hard. So on MVTec AD 2 the tiered gate never deployed directly (it equalled
`always_gate`), and the three-tier gate refused every verified candidate, clean ones included. Those
refits were harmful in 67% of units when deployed unchecked, so refusing them was cheaper than gating
them, but not updating at all was cheaper than both (663.4 against 678.1 and 680.8). We therefore test
the three-tier gate, not the tiered gate, against the full gate on real shifts.

## Declared tests

Unit of analysis: the seed, 10 seeds (VisA: mean over 3 backbones × 8 shifts × 3 sources; real: mean
over 4 datasets × 3 sources). Wilcoxon signed-rank, two-sided, Holm over 4 tests (family T). Predicted
directions:

1. simulated shifts, cost: `three_tier` − `tiered` **lower**;
2. real shifts, cost: `three_tier` − `tiered` **lower**;
3. real shifts, cost: `three_tier` − `always_gate` **lower**;
4. real shifts, harmful updates: `three_tier` − `never_gate` **lower**.

**Supported** if all four come out in the predicted direction with Holm p < 0.05; otherwise not
supported, and each test is reported as it comes.

## What would count against us, disclosed now

- On real shifts, refusing clean candidates because the noise estimate reads hard data as noisy throws
  away updates that could have helped. If not updating at all is cheaper than every updating policy on
  real shifts (as on MVTec AD 2 practice seeds), we report it: there the right action is to keep the
  model and investigate, which the gate cannot tell apart from bad labels.
- The tiered gate (Amendment 19) may never use its direct tier on real shifts; we report its direct
  share per dataset.
- Refusing can only remove updates, so the three-tier gate cannot have more harmful updates than the
  tiered gate; its gain is labels, and it is small on simulated shifts (about 4 per unit on practice
  seeds).
