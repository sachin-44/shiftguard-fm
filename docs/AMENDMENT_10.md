# Amendment 10: a longer deployment, a stricter retrain trigger, and the rule without bought labels

Declared on 19 Dec 2026, before any run on its seeds (1400–1409). Every earlier result is kept as
reported. Free GitHub CPU runners only; no GPU hours and no new data access.

## Why

Amendment 9 found that retraining on the images the review rule already sends to people does not
beat the rule alone over all changes; it won only under strong shifts, significantly on KSDD2. A
strict reviewer's main objection therefore still stands: the saving comes from the rule, and the
controller adds nothing to it. Amendment 9 also showed that the verified labels the protocol buys
for monitoring (about 30 of every 52 to 91 per run) are never used by a policy that never
retrains. Two questions follow, both asked here.

1. **Deployment length.** Every earlier stream had 24 batches with the change at batch 8, so a
   retrain could pay back over at most 400 images. A retrain's price is paid once, while what it
   saves accrues per image. Does retraining that is triggered only by cost evidence beat the rule
   alone over a deployment three times as long?
2. **Labels.** What does the review rule cost when it buys no labels at all, and can a controller
   that buys none, or buys them only on demand, still retrain usefully?

## What was tried on the tuning seeds (100–102 only; VisA DINOv2 and MVTec AD 2, the features available locally)

Cost per run, mean over the three tuning seeds and every scenario of the part.

| Design | Stream | VisA DINOv2 | MVTec AD 2 |
|---|---|---|---|
| `static_chow` (the rule, buys labels at rate 0.5) | 24 batches | 54.3 | |
| `sg_learn` (Amendment 9) | 24 batches | 54.5 | |
| `static_free` (the rule, buys no labels) | 24 batches | 24.3 | |
| `sg_free` (learns from reviews only, label-free trigger R8) | 24 batches | 24.3, never retrained | |
| `periodic_free` (retrain every 6 batches on reviews only) | 24 batches | 37.7 | |
| `static_chow` | 72 batches | 169.4 | 239.5 |
| `sg_learn` | 72 batches | 166.9 | 238.9 |
| `sg_cost` (retrains only on the cost trigger R7) | 72 batches | 165.5 | 238.9 |
| `sg_cost_lean` (`sg_cost` buying labels at rate 0.1) | 72 batches | 97.2, never retrained | |
| `sg_demand` (no labels until a drift episode, one investigation each) | 72 batches | 91.1 | |
| `static_free` | 72 batches | 79.1 | 150.1 |

What this showed, and why three designs were dropped:

- **A label-free trigger cannot see the harmful shifts.** Under heavy blur and JPEG, the frozen
  DINOv2 head becomes confidently wrong: the rule reviews fewer images (281 and 282 per run against
  450 unchanged) while errors rise eight- to elevenfold. A trigger built on the model's own expected
  cost (rule R8, `sg_free`) therefore never fired. Dropped.
- **Labels on demand cost more than they save** (`sg_demand`): partial changes switch the drift
  check on and off, so it opened many episodes, and three batches of labels were too few for a
  candidate to pass the gate. Dropped. Buying labels at a lower rate (`sg_cost_lean`) never
  gathered enough labels to retrain. Dropped.
- **A longer deployment turns retraining from a loss into a small gain under strong shifts**: on
  VisA DINOv2 at 72 batches `sg_cost` was cheaper than the rule on heavy blur, JPEG and lens dirt on
  all three tuning seeds, and 2.3% cheaper overall, with fewer unneeded retrains than `sg_learn`
  (0.08 against 0.23 per run). On MVTec AD 2 it tied.
- **The largest saving is not retraining**: the rule that buys no labels costs about half as much
  as the rule that buys them, on both datasets and both stream lengths.

## Method (frozen from here)

- **Stream**: 72 batches of 25 images, the change at batch 8 (64 batches after it). Everything else
  as in Amendments 8 and 9: the same scenarios, costs, frozen thresholds, drift check and gate.
- **`sg_cost`**: `sg_learn` of Amendment 9 (learns from reviewed images, cost gate, rollback), except
  that the accuracy alarm (rule R3) no longer retrains; only the cost trigger R7 does. It buys
  verified labels at the protocol's rate (0.5), like `static_chow` and `sg_learn`.
- **`static_free`**: the rule alone (`static_chow`), buying no verified labels. It makes exactly the
  same decisions as `static_chow` (tested in `tests/test_amendment10.py`), so its saving is the label
  spend; it is reported as accounting, not tested.
- Policies run: `static`, `static_chow`, `static_free`, `sg_learn`, `sg_cost`. `sg_free`,
  `sg_demand` and `sg_cost_lean` stay in the code for the record and are not run.

## Runs

Fresh seeds 1400–1409, never used before, on the same eight parts as Amendments 8 and 9: VisA with
DINOv2, CLIP and SigLIP; KSDD2; MVTec AD 2; Real-IAD; M2AD camera; M2AD lighting. 80 jobs on free
GitHub runners (`.github/workflows/amendment10.yml`), merged with `scripts/merge_amendment10.py`,
analysed with `python -m shiftguard.amendment10`.

## Declared tests (Wilcoxon signed-rank on per-seed totals, two-sided, Holm within each family)

- **Family J (primary)**: operational cost, `sg_cost` − `static_chow`, every scenario, on each of
  the eight parts (8 tests). This asks whether retraining saves cost beyond the rule over a long
  deployment.
- **Family K**: operational cost, `sg_cost` − `static_chow`, under the three strong shifts (heavy
  blur, JPEG, lens dirt) on the four parts that have them (4 tests); unneeded retrains, `sg_cost` −
  `sg_learn`, every scenario, eight parts (8 tests). 12 tests.
- **Declared accounting (no test)**: cost per run of `static_free` against `static_chow` and
  `static`, and the label spend per run of `static_chow`.
- **Exploratory, uncorrected**: `sg_learn` − `static_chow`; `sg_cost` − `static_free`; `sg_cost` −
  `static`; decision errors `sg_cost` − `static_chow`; harmful updates `sg_cost` − `sg_learn`.

Whatever the result, it is reported in the paper, including the comparison `sg_cost` −
`static_free`, which the tuning seeds suggest the controller will lose because it buys labels.
