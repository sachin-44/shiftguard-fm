# Amendment 19: a risk-tiered gate

Declared on 21 Dec 2026, before any run on its test seeds (2100–2109). Every earlier result is kept as
reported. Free GitHub CPU runners only; no GPU hours and no new data access.

## Why

Amendment 18 found, against us, that a refit on clean verified labels was cheaper **without** the gate
(262.3 against 322.1): the gate's 120 extra labels, and the good candidates it blocked, cost more than the
harm it prevented. The gate earned its labels only on risky candidates (label-free pseudo-labels, noisy
labels). This amendment tests a gate that spends labels only where the risk is.

## Design (frozen from here)

For each seed, backbone (DINOv2-S/14, CLIP ViT-B/16, SigLIP ViT-B/16) and each of the eight
pre-registered VisA shifts, three candidate models are built from the deployed model's training data:

| Source | Candidate |
|---|---|
| `clean` | refit on 200 verified shifted images, labels correct (weight 3) |
| `noisy` | the same 200 images with each label flipped with probability 0.25 (the stream's declared contamination) |
| `selftrain` | Amendment 18's label-free candidate (confident pseudo-labels, score ≥ 0.9 or ≤ 0.1) |

Four policies decide whether each candidate replaces the deployed model:

| Policy | Rule | Extra verified labels |
|---|---|---|
| `no_update` | keep the deployed model | 0 |
| `never_gate` | deploy every candidate | 0 |
| `always_gate` | every candidate through ShiftGuard's gate on m = 120 verified shifted images (frozen settings; label-free candidates need gain ≥ 0.04, as in Amendment 18) | 120 |
| `tiered` | a candidate trained on verified labels whose cross-validated label-noise estimate on its own 200 labels (no extra labels) is at most **tau = 0.20** is deployed directly; every other candidate goes through the gate as in `always_gate` | 0 or 120 |

Outcomes on the held-out shifted test split, as in Amendment 18: balanced accuracy (BA); **harmful
update** = a deployed new model whose shifted BA is more than 0.01 below the old model's; **cost** = 1 per
wrong decision over 1,600 later items + 0.1 per verified label + 25 per harmful update.

**Design on practice seeds 100–102 only** (DINOv2 and CLIP, 144 units, 48 per source;
`results/amendment19/design/`). tau was chosen from {0.05, 0.10, 0.15, 0.20, 0.25} as the first value
with the lowest mean cost:

| Policy | Shifted BA | Harmful | Labels | Cost |
|---|---|---|---|---|
| no_update | 0.701 | 0.0% | 0 | 394.6 |
| never_gate | 0.708 | 48.6% | 133 | 471.4 |
| always_gate | 0.721 | 2.1% | 253 | 382.4 |
| tiered, tau 0.05 | 0.721 | 2.1% | 252 | 382.3 |
| tiered, tau 0.10 | 0.721 | 3.5% | 225 | 378.1 |
| tiered, tau 0.15 | 0.727 | 4.2% | 214 | 366.8 |
| **tiered, tau 0.20** | **0.728** | **4.2%** | **213** | **361.7** |
| tiered, tau 0.25 | 0.728 | 4.2% | 213 | 361.7 |

The noise estimate separated the sources cleanly on practice seeds: clean candidates mean 0.092 (max
0.155), noisy candidates mean 0.351 (min 0.275). At tau 0.20 every clean candidate went direct and every
noisy one was gated (label-free candidates are always gated).

## Declared tests

Unit of analysis: the seed (mean over 3 backbones × 8 shifts × 3 sources), 10 seeds; Wilcoxon
signed-rank, two-sided, Holm over 3 tests (family S). Predicted directions:

1. cost: `tiered` − `always_gate` **lower**;
2. harmful updates: `tiered` − `never_gate` **lower**;
3. cost: `tiered` − `never_gate` **lower**.

**Supported** if all three come out in the predicted direction with Holm p < 0.05; otherwise not
supported, and each test is reported as it comes.

## What would count against us, disclosed now

- On practice seeds the tiered gate let through **more** harmful updates than the full gate (4.2%
  against 2.1%): the clean candidates it deploys directly are occasionally harmful (10.4% of clean units).
  The tiered gate trades a little safety for fewer labels; the fresh seeds report that trade as it comes
  (`harmful_tiered_minus_always_gate_per_seed` in the analysis), and it is not part of the claim.
- On label-free candidates alone, deploying without any check was cheaper than gating on practice seeds
  (322.1 against 379.8) only because it buys no labels, while being harmful 73% of the time; we report
  the by-source table as it comes.
- The noise estimate needs the candidate's labels to be its own; it cannot screen label-free candidates,
  which is why they are always gated.
