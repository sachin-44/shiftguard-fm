# Amendment 34: the priced buy rule with a guarantee over the whole stream

Committed before any practice run of this amendment. Part 1 fixes the method, the practice design and
the rule that picks a variant; part 2 (the declared test) is added after the practice runs and before
any test seed is run.

## Why

Amendment 32's rule recovered 39% to 63% of a hindsight oracle's saving on three real streams
(Amendments 32 and 33), but (a) its interval was per probe (one-sided, level 0.20), so nothing bounded
the chance of a harmful deployment over a whole stream, however often it looked; (b) its identity
D(2q - 1) assumed a two-way decision; (c) the closest prior work, DISCERN (arXiv 2609.17560) and
ease.ml/ci (MLSys 2019), had not been run against it (`docs/NOVELTY_CHECK.md`).

## The method (`clearstream._buy_decide`)

At each period with labels on offer, with H = items per period x price of an error, R = periods left,
C = price of one harmful update (25) and p = price of a label (0.1):

1. Skip (buy nothing) when the last upper bound on the per-item saving, times H x R, cannot pay for the
   s training labels and the first look of a probe.
2. Otherwise buy s = 50 training labels, refit a candidate on every label held, and find the
   disagreements between the candidate and the deployed model on the newest period's other, unlabelled
   images: N of them, share D. Only there can the error rates differ.
3. If D x H x R < C, no deployment can pay: stop. Otherwise label disagreements one at a time in a random
   order, without replacement, and look after 8, 16, 32, ... labels up to the cap k. At each look,
   bound the per-disagreement gain g = p+ - p- (p+: share where only the candidate is right; p-: only
   the deployed model) exactly from the finite pool: hypergeometric bounds on each count at level
   delta / (2 x periods x looks). Both wrong counts zero, so this holds for any number of classes.
4. Deploy as soon as D x lower(g) x H x R >= C; stop without deploying as soon as
   D x upper(g) x H x R < C, or at the cap. Probe labels (verified) also train later candidates.

**Guarantee (Theorem 1 in the paper).** By the union bound over every look of every period, with
probability at least 1 - delta all bounds in the stream hold at once, whatever the stopping times. On
that event every deployment's true saving on the newest period's pool, over the periods left, is at
least C > 0: so the chance that a stream contains any deployment that is worse than the deployed model
on the pool it was judged on is at most delta. It says nothing about later periods drifting further:
that gap is what the hindsight oracle measures.

## Baselines added

- **DISCERN** as a promotion gate on a candidate refitted every period (s = 50): Tier 0 promotes with no
  labels when D < eps; Tier 1 labels disagreements (with replacement, repeats free), keeps the
  predictable plug-in empirical-Bernstein confidence sequence (Waudby-Smith and Ramdas 2024) of the loss
  difference and promotes on SAFE(eps) (D x upper < eps), refuses on REGRESSION or at 200 distinct
  labels; eps = 0.01 (its default), delta = 0.05 over the stream split evenly over periods.
- **ease.ml/ci**, condition `n - o > 0 +/- 0.01` in fp-free mode, delta = 0.05 split over the periods
  (non-adaptive union), active labelling of the disagreements only with Hoeffding's sample size.
- The frozen Amendment 32 rule, never updating, RAR, UPF, CARA-CT, the plain statistical gate,
  ShiftGuard's price-checked rule (Amendment 29), every earlier ShiftGuard policy and the hindsight oracle,
  unchanged.

## Practice and the choice of variant

Practice seeds 100-102, practice labels only: CLEAR-10 (baseball, bus, camera) and the camera traps
(aepyceros melampus, bos taurus, empty). Snapshot Serengeti has no practice labels and is not used in
practice. Variants (`params.yaml` amendment34 design_grid): delta 0.10 with k = 40, 80 or 160, and
delta 0.20 with k = 80. **Rule fixed now:** the variant with the highest recovered share of the oracle's
saving, averaged over the two practice streams (ties: the earlier variant in the grid), is chosen
(`buy_check.design`).

## Part 2: the declared test (added after the practice runs, before any test seed was run)

**Practice result** (`results/amendment34/design.json`, 36 streams per practice stream): recovered share
of the oracle's saving, CLEAR-10 / camera traps: delta 0.10 with k = 40: -0.98 / 0.57; k = 80: -0.90 /
0.63; **k = 160: -0.34 / 0.69**; delta 0.20 with k = 80: -0.65 / 0.40. The rule picks **buy_d10_k160**
(mean 0.175). For reference on the same practice streams: the frozen Amendment 32 rule -0.27 / 0.48,
DISCERN -7.75 / 0.54, ease.ml/ci -7.07 / -0.04, RAR -1.99 / 0.15. On the practice camera traps the rule
made 0.31 harmful updates per stream (balanced accuracy down by more than a point on the next period),
the oracle 0.25, DISCERN 0.64.

**Test.** Fresh seeds, the earlier test labels of each stream: CLEAR-10 3600-3609 (cosplay, dress,
hockey, laptop, racing, soccer, sweater), camera traps 3700-3709 (Amendment 30's seven test labels),
Snapshot Serengeti 3800-3809 (Amendment 33's seven labels; no longer untouched, since Amendment 33 ran an
earlier rule on them). Unit: the seed (mean over labels and the four conditions). Wilcoxon signed-rank,
Holm over the twelve predictions (family ZH, `params.yaml` amendment34 declared):

1-4. Camera traps: the rule costs less per stream than never updating, DISCERN, ease.ml/ci and RAR.
5-8. Snapshot Serengeti: the same four.
9. CLEAR-10: the rule costs at most 1% more than never updating (non-inferiority; never updating was
   close to the oracle on CLEAR-10's practice streams).
10-12. CLEAR-10: the rule costs less than DISCERN, ease.ml/ci and RAR.

Point predictions: recovered share at least 0.25 on the camera traps and on Snapshot Serengeti; on
every stream, the share of streams with any deployment whose true gain on the pool it was judged on is
below zero is at most delta = 0.10 (Theorem 1's event, `docs/THEORY.md`).

**Failure** is any of the twelve predictions not holding; it is reported as it falls. The comparison
with the Amendment 32 rule, the harmful updates by the balanced-accuracy criterion and the miss and
false-alarm split are reported without a prediction. The test is run once and then repeated on the same
seeds on whichever machines GitHub assigns, with one processor feature set (no AVX-512 code paths in
NumPy) added to the earlier pinning, to measure whether reruns are now identical.
