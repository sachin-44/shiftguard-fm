# Amendment 44: what a label costs, and deploying on any proven gain

Committed before any run of this amendment.

**Why.** Amendment 43 found that the rule's decisions add nothing to price-aware DISCERN on cost at the
declared label price (a tenth of a false alarm), while the rule uses a quarter to a half of DISCERN's
labels. DISCERN does not use a label's price; the rule does. So the comparison depends on the price of
a label, and this amendment measures that dependence over a declared range, including where the rule
loses.

**Related work checked.** The closest papers do not price labels: RAR (retrain, alert or rollback;
Sadeghian et al. 2026) takes label delay as given and prices retraining, alerts and rollbacks; CARA
(Mahadevan and Mathioudakis, cost-effective retraining) prices retraining compute against staleness;
DISCERN and ease.ml/ci minimise labels for a fixed tolerance without a price. RAR and CARA are already
baselines here.

**Where it flips, from runs already made (Amendment 43, price 0.1).** Re-pricing the labels each policy
bought, with its behaviour held fixed, the rule and priced DISCERN cost the same at about 1.5 false
alarms per label on M2AD lighting and 1.8 on M2AD views; on Real-IAD the rule already ties or wins
at 0.1. Held fixed, this understates the rule, which buys fewer labels as they get dearer.

**Prices (a false alarm = 1, a miss = 10).** 0.1, the declared default since Amendment 19 (a label
costs a tenth of a wrongly flagged part: a quick check of an image by an operator); 1 (verifying a part
takes as long as handling one false alarm, which is the usual case when the check is a second look by
the same inspector); 3 (an expert or a destructive or bench test for each label, as in electronics or
pharmaceutical inspection). No other price is run.

**One change to the rule, chosen on practice data.** Amendment 43 traced the rule's loss on M2AD to
caution: it deploys only when the lower bound on the saving over the periods left pays for one harmful
update. `gain_k16` deploys as soon as the lower bound on the pool gain is above zero (otherwise
Amendment 43's chosen rule, strat_k16). Theorem 1 still holds: with probability at least 1 - delta every
deployment makes fewer errors, at the declared prices, on the pool it was judged on (the event bounded
is the same; only the threshold moves from C / (H R) to 0). Practice: CLEAR-10 and WCS practice labels,
seeds 100-102, misses at ten false alarms, price 0.1; the higher recovered share averaged over the two
streams wins (ties: fewer labels). Two candidates only: gain_k16 and strat_k16.

**Baselines.** Price-aware DISCERN at its budget as in Amendment 41 (50 training labels and up to 200 check
labels a period) and at a smaller budget (25 and up to 50), price-aware ease.ml/ci, Amendment 43's rule, never
updating, the best possible policy. "Best DISCERN" is the cheaper of the two DISCERN budgets on each
world and price, picked on the test data itself, which favours DISCERN.

**Test (family ZP, Holm over fourteen).** Fresh seeds: M2AD lighting 6500-6504, M2AD views 6600-6604,
Real-IAD's ten untouched categories 6700-6704 (touched once, in Amendment 43). The unit of the test is
one category on one seed (its mean cost over the four start and label conditions), 50 units per world;
Wilcoxon signed-rank over units. Predictions, with buy5 the chosen rule:
- at price 3, buy5 costs less than best DISCERN on all three worlds;
- at price 0.1, best DISCERN costs less than buy5 on both M2AD worlds (our loss, predicted);
- at every price, buy5 costs less than never updating on all three worlds (nine predictions).
At price 1 no prediction against DISCERN is made; the result is reported. Failure: any prediction not
holding, reported as it falls, with the whole price range.
