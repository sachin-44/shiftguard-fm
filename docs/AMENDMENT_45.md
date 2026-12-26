# Amendment 45: check the period you will serve

Committed before any run of this amendment. Background: docs/IDEA_SEARCH.md, second round.

**Why.** Every run before this one bought labels and checked a candidate on the period just past, then
served the next period with it. On the inspection worlds a period is a new lighting, view or camera, and
a gain proven on the last one kept only 6% to 64% of its size on the next (median); 27% to 36% of the
rule's first deployments made the next period worse. On practice data (seeds 100-102), buying and
checking on the period about to be served cut that share on M2AD lighting from 34% to 4% and the rule's
cost by 8.8%; price-aware DISCERN's cost fell by 18.5%; CLEAR-10 changed by 1.5% for the rule.

**Change.** `pool_lag` 0: the labels on offer, the candidate's training labels and every check come from
the period about to be served (its training split; the cost is still counted on its test split). Every
policy, baselines included, uses the same pool. Lag 1 is the protocol of every earlier run. The
realistic reading: items of the new condition arrive first, labels for a few of them come back quickly,
and the decision is made before the rest are served. When labels come back only after the period, lag
0 is not available; that case is not tested here.

**Test (family ZQ, Holm over eight, Wilcoxon over units of one category on one seed).** Fresh seeds;
misses at ten false alarms on the inspection worlds, equal prices on the census and arXiv streams.
Amendment 43's rule and price-aware DISCERN cost less at lag 0 than at lag 1 on M2AD lighting
(7000-7004), M2AD views (7100-7104) and the ten untouched Real-IAD categories (7200-7204): six
predictions. Where a period is a year (census 7300-7309, arXiv 7400-7404), the rule at lag 0 costs at
most 2% more than at lag 1: two predictions. Failure: any prediction not holding, reported as it falls.

**What this would and would not show.** It is a protocol result for every guarded update policy, not
a win for our rule over DISCERN; on practice data DISCERN gained more from it than our rule did.
