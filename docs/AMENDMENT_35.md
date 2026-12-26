# Amendment 35: the frozen buy rule on inspection data, with misses priced

Committed before any run of this amendment (a smoke run on seed 99, one category per world, checks only
that the code runs; its numbers are not analysed).

## Why

Every win of the update-buying rule so far is on everyday or wildlife photographs, while the project is
about visual inspection; and on Snapshot Serengeti the win was fewer false alarms bought with more
misses: it would vanish if a miss cost more than about 6.4 false alarms (checked from the released
per-period files). In inspection a missed defect usually costs more than a false
alarm.

## Data: inspection conditions as periods (`src/shiftguard/inspect_stream.py`)

- **M2AD lighting:** M2AD's ten illuminations in the dataset's own order, one per period (ten periods).
- **M2AD camera views:** its twelve views in their own order (twelve periods).
- **Real-IAD cameras:** its five camera positions C1-C5 (five periods).

These are real recorded changes of lighting or camera, taken in a fixed order; they are not time.
Objects (scenes) are split 70/30 into train and test with seed 3535, whole. One stream per product
category, target "defect"; M2AD's ten categories; Real-IAD's ten categories drawn with
default_rng(3535) from its thirty, before any run. Same stream design as Amendments 26 to 34 (items per
period 1,600, 200 labels and 120 holdout for the gated policies, four conditions: full or small start,
clean or 25% wrong labels).

## Prices

A missed defect costs 10, a false alarm 1 (per item), a label 0.1, a harmful update 25. Every policy is
scored on these prices; the oracle optimises them.

## Method (frozen) and the cost-weighted form

Amendment 34's chosen rule (s = 50, k = 160, delta = 0.10), unchanged, except that the gain it bounds is
now the pool's saving at these prices: on each disagreement either the candidate says defect and is
right (+10 per item: the deployed model missed it), says defect and is wrong (-1), says good and is
right (+1) or says good and is wrong (-10). Each of the four counts is bounded exactly from the finite
pool at a quarter of the per-look level, so Theorem 1 (`docs/THEORY.md`) holds as stated with the
saving at these prices in place of the error. Ablation: the same rule ignoring the prices
(`buy_sym`, symmetric).

## Baselines

Never updating, DISCERN and ease.ml/ci (promotion gates as in Amendment 34), RAR, UPF, CARA-CT, the
plain statistical gate, ShiftGuard's earlier policies, the frozen Amendment 32 rule and the hindsight
oracle, as in Amendment 34. None of them is told the prices except the oracle (and ShiftGuard's
price-checked rule, through its error prediction).

## Declared test

Fresh seeds: M2AD lighting 3900-3909, M2AD views 4000-4009, Real-IAD 4100-4109. Unit: the seed (mean
over the ten categories and four conditions). Wilcoxon signed-rank, Holm over twelve (family ZI):

1-4. M2AD lighting: the rule costs less per stream than never updating, DISCERN, ease.ml/ci and RAR.
5-8. M2AD views: the same four.
9-12. Real-IAD cameras: the same four.

Point prediction: on each world, the share of streams with any deployment whose true saving (at these
prices) on the pool it was judged on is below zero is at most 0.10.

**Failure** is any prediction not holding, reported as it falls. Without a prediction: the symmetric
ablation, the recovered share of the oracle's saving, misses and false alarms, and harmful updates by
the balanced-accuracy criterion.

*Note added 26 Dec 2026, before any test seed of this amendment finished:* the test runs were stopped
after two jobs had started and before any result was read, so that Amendment 39's rule (priced stopping,
chosen on practice data) can run beside Amendment 34's in the same jobs. Amendment 39's part 2 will add
its own predictions on these worlds; the twelve predictions above are unchanged.
