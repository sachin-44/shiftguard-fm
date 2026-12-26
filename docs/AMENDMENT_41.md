# Amendment 41: is the inspection win the price or the method?

Committed before any run of this amendment.

**Why.** In Amendment 35, DISCERN, ease.ml/ci and the plain gate judged updates by plain error while the
rule was told that a missed defect costs ten false alarms. The rule with the prices ignored also lost
money, so the win could come from the price alone. DISCERN's framework covers cost-sensitive losses
(any prediction-determined loss), and ease.ml/ci's condition can be stated at the prices.

**Change.** Two price-told gates beside Amendment 35's set: **DISCERN, weighted** (its loss difference on
a disagreement is -10, +1, -1 or +10 by which model says defect and which is right; bound B = 10; Tier 0
when B x D < eps; otherwise as in Amendment 34) and **ease.ml/ci, weighted** (n - o measured at the prices,
Hoeffding's sample size with range 2B). Everything else unchanged.

**Main test.** Fresh seeds: M2AD lighting 5000-5009, M2AD views 5100-5109, Real-IAD 5200-5209; misses
priced at ten false alarms. Declared (family ZM, Holm over six, Wilcoxon over seeds): on each world,
Amendment 34's rule (misses priced) costs less per stream than weighted DISCERN and than weighted
ease.ml/ci. Failure: any prediction not holding; if the rule does not beat the price-told gates, the
claim that it beats DISCERN on inspection data is withdrawn.

**Where the win starts and ends (exploratory).** M2AD lighting (seeds 5300-5302) and Real-IAD (5400-5402)
with a miss priced at 1, 3 and 30 false alarms: every policy, weighted gates included; reported as
the rule's cost minus each other policy's, with no prediction.
