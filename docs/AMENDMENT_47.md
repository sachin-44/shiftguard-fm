# Amendment 47: fewer harmful updates from the shipped rule, at the same cost

Committed before any run of this amendment.

**Why.** On Amendment 45's fresh seeds (checks on the period just past), the rule the system now ships
(Amendment 43's `strat_k16`) made 0.20 harmful updates per stream on M2AD lighting, 0.38 on M2AD views and
0.21 on the untouched Real-IAD categories, against 0.035, 0.075 and 0.025 for the tuned gate it replaced.
An update is harmful when balanced accuracy on the next period's test items falls by more than 0.01,
but the rule proves a gain in the priced error (a miss at ten false alarms), which can rise while
balanced accuracy falls (idea search, candidate M).

**Variants (practice data only, then a fresh test).**
- `ba_guard`: the same rule, and deploy only if a lower bound on the change in balanced accuracy, from the
  same two exact counts (caught defects and correctly passed good items, each at the rule's level) and
  the defect rate estimated from the period's 50 bought training labels, is at least -0.01. The cost
  bound and the stopping are unchanged; a failed guard means label on, not stop.
- `harm2`: the same rule with the bar doubled: deploy when the lower bound on the saving covers two
  harmful updates (and stop when the upper bound cannot).

**Choice (fixed now).** Practice seeds 100-102 on CLEAR-10, the camera traps (misses at ten false alarms,
as in Amendment 43's practice) and M2AD lighting. Among `strat_k16`, `ba_guard` and `harm2`, keep those
whose mean cost per stream, averaged over the three practice worlds as a ratio to `strat_k16`'s, is at
most 1.01; of those, choose the one with the fewest harmful updates per stream (averaged over the three
worlds); ties go to the lower cost. If `strat_k16` itself is chosen, no fresh test runs.

**Test (family ZS, Holm over six).** Fresh seeds, checks on the period just past, label price 0.1, misses
at ten: M2AD lighting 7800-7804, M2AD views 7900-7904, the ten untouched Real-IAD categories 8000-8004.
On each world the chosen variant makes fewer harmful updates per stream than `strat_k16` (Wilcoxon over
units of one category on one seed), and costs at most 1% more (non-inferiority, Wilcoxon on the
difference minus 1% of `strat_k16`'s cost): six predictions. Failure: any prediction not holding.
