# Amendment 29: buy labels only when the predicted saving covers their price

Declared on 23 Dec 2026 (IST), before any run on its test seeds (3100–3109). Every earlier result is kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access (CLEAR-10 DINOv2 features
as in Amendments 26 and 27; everyday photos, not an inspection line).

## Why

In Amendments 27 and 28, buying labels only when the drift test fired beat scheduled retraining, but
not updating stayed cheaper (by 3.9% to 5.3% with DINOv2), because the test sometimes fires on changes
that do not raise errors enough to repay the labels. This round adds the missing price check: a change
is worth paying for only if the errors it causes cost more than the labels.

## Design (frozen from here; `src/shiftguard/clearstream29.py`)

Amendment 27's design, with one policy added, **ShiftGuard, cost-aware**: when the frozen drift test
fires, it estimates, without labels, how much the deployed model's error rate rises on 500 unlabelled
images of the new period, using average thresholded confidence (Garg et al., 2022: the margin below
which the share of the deployed model's calibration images equals its error there, applied to the new
images). It buys the 200 labels and 120 holdout labels, and gates the candidate, only if that rise times
the 1,600 items of one period covers their declared price (320 × 0.1 = 32, so a rise of at least 0.02).
That threshold is the ratio of declared prices, not tuned.

Practice classes baseball, bus and camera with seeds 100–102 (`results/amendment29/design.json`): the
estimated rise never reached 0.02 (largest 0.016), so the cost-aware policy never bought labels and
cost exactly what not updating cost in every condition (109.0, 127.8, 164.9 and 249.0 per stream),
against 146.0, 149.1, 207.0 and 252.6 for Amendment 27's ShiftGuard. The test uses the seven other
classes and **fresh seeds 3100–3109**.

## Declared predictions

- **Point prediction:** over all four conditions, the cost-aware policy's mean cost per stream is within
  1% of not updating's.
- **Tests** (family ZC; unit: the seed, 10 seeds, each the mean over the seven classes and four
  conditions; Wilcoxon signed-rank, two-sided, Holm over 2):
  1. cost per stream: cost-aware − Amendment 27's ShiftGuard **lower**;
  2. cost per stream: cost-aware − update every period **lower**.

**Supported** if the point prediction holds and both tests come out as predicted with Holm p < 0.05.

## What would count against us, disclosed now

- **On this stream the rule reduces to never updating.** It never bought labels on practice classes,
  so it cannot be more accurate than not updating here, and we do not claim it is.
- **This round does not show that the rule updates when errors do rise.** Label-free signals can miss a
  harmful change (Amendment 10 found that DINOv2 is confidently wrong under heavy blur), and then this
  rule would not buy labels when it should. It is a cost guard for slow, mild drift, not a detector.
- The error estimate is only as good as the calibration images it is anchored on; we report how often
  it was above the threshold.
