# Amendment 27: on a real ten-year stream, update only when the drift test fires

Declared on 23 Dec 2026 (IST), before any run on its test seeds (2900–2909). Every earlier result is kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access (CLEAR-10 features as in
Amendment 26; everyday photos, not an inspection line).

## Why

Amendment 26 found that on CLEAR-10 not updating was cheapest: buying 200 labels every period costs
more than the errors the updates save, because the frozen model barely drifts over ten years. The
common practice it competes with is scheduled retraining. ShiftGuard's controller is meant to buy
labels only when its drift test says the inputs have changed. This round tests that full rule on the
same real stream.

## Design (frozen from here; `src/shiftguard/clearstream27.py`, which adds two policies to Amendment 26's code)

Everything is Amendment 26's design (two starts, clean or 25%-flipped labels, the same label and holdout
draws, costs and harm definition). Two policies are added:

- **ShiftGuard (update when drift fires, gated)**: at the start of each period from 3 on, Amendment 6's
  nearest-neighbour drift test (frozen: alpha 0.01, window of 100 images, reference = the first labelled
  training images, null from its calibration images) looks at 100 unlabelled images of the new period.
  Only if it fires does the policy buy the 200 labels and the 120 holdout labels and put a candidate,
  refitted on every label it has bought so far, through the frozen gate.
- **Update when drift fires, no gate**: the same trigger, deploys every candidate.

Nothing was tuned: the drift test and the gate are frozen from Amendments 6 and 1. Practice classes
baseball, bus and camera with seeds 100–102 (`results/amendment27/design.json`); the drift test fired
in 1% to 19% of periods. Per stream of nine periods:

| Practice: cost (harmful updates) | No update | Update every period | Gate every period | Drift fires, no gate | ShiftGuard |
|---|---|---|---|---|---|
| full/clean | 109.0 (0) | 284.1 (0.33) | 377.7 (0.22) | 133.4 (0.11) | 146.0 (0.11) |
| full/noisy | 127.8 (0) | 870.8 (2.33) | 383.8 (0) | 461.0 (0.67) | 149.1 (0) |
| small/clean | 164.9 (0) | 346.4 (1.00) | 400.1 (0.67) | 254.5 (0.33) | 207.0 (0) |
| small/noisy | 249.0 (0) | 1708.4 (2.33) | 505.0 (0) | 373.7 (0.11) | 252.6 (0) |

The test uses the seven other classes and **fresh seeds 2900–2909**.

## Declared predictions

Family Z (unit: the seed, 10 seeds, each the mean over the seven classes and over the conditions named;
Wilcoxon signed-rank, two-sided, Holm over 4):

1. all four conditions, cost per stream: ShiftGuard − update every period **lower**;
2. all four conditions, cost per stream: ShiftGuard − gate every period **lower**;
3. all four conditions, harmful updates: ShiftGuard − update every period **lower**;
4. the two wrong-label conditions, harmful updates: ShiftGuard − update when drift fires without a gate
   **lower**.

**Supported** if all four come out as predicted with Holm p < 0.05.

## What would count against us, disclosed now

- **Not updating is still expected to be the cheapest policy.** On practice classes ShiftGuard cost 1%
  to 34% more than not updating, because the drift test sometimes fires and the labels it then buys
  are not repaid. We report this for every condition.
- With the small start, updating every period through the gate was more accurate (0.956 against 0.947
  for ShiftGuard on practice classes); ShiftGuard gives up that accuracy to save labels.
- Test 4 rests on few events: without wrong labels arriving at a time the drift test fires, there is
  nothing to block.
