# Amendment 46: let the system pick the check from the prices

Committed before any run of this amendment.

**Why.** Amendment 44 found that no single check wins at every label price. With a miss priced at ten
false alarms, price-aware DISCERN (Balachandran, arXiv 2609.17560; Amendment 41's `discern_w`) was
cheaper than our rule (Amendment 43's `strat_k16`) at a label price of 0.1 and, on M2AD, at 1, and our
rule was cheaper at 3 on all three factory worlds. A deployed system is told its prices, so it can pick.

**Rule (fixed from Amendment 44's runs, which serve as practice data here).** Use our rule when a
label costs at least tau false alarms, otherwise price-aware DISCERN. Candidates: tau = 0.3 (between the
prices 0.1 and 1) and tau = 2 (between 1 and 3); pick the one with the lower cost summed over Amendment
44's three worlds and three prices. From `results/amendment44/analysis.json`: tau = 0.3 gives 154,181,
tau = 2 gives 152,382, so **tau = 2**. The rule assumes misses at ten false alarms, as in every run
here; at other miss prices tau is untested.

**Test (family ZR, Holm over six, Wilcoxon over units of one category on one seed, cost summed over
the three prices).** Fresh seeds, label prices never used before: 0.3, 1.5 and 5 false alarms (misses
at 10). M2AD lighting 7500-7504, M2AD views 7600-7604, ten untouched Real-IAD categories 7700-7704,
checks on the period just past (lag 1, the protocol of Amendments 34 to 44). On each world, the
price-picked check costs less than our rule alone (one prediction) and less than price-aware DISCERN
alone (one prediction): six predictions. Failure: any prediction not holding, reported as it falls.

**What this would show.** That a system told its prices does at least as well as either check alone
over a range of prices. It is an engineering result; neither check is new to this amendment.
