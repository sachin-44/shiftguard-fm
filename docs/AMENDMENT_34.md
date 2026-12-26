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
