# Amendment 48: a second head type

Committed before any run of this amendment. Background: the weakness study of 28 Dec 2026 (section 2.5,
"one head type"): every result so far uses logistic regression on frozen embeddings.

**Why.** A reviewer can say the update rule only works because a linear head barely changes between
refits. A head with a hidden layer changes more from one refit to the next, so an update can win back
more and can also do more harm. If the ranking of the policies holds with such a head, the result is
not tied to one model class; if it does not, we report that.

**Change.** The head's classifier becomes one hidden layer of 64 ReLU units (scikit-learn
`MLPClassifier`, its default settings otherwise, at most 200 steps, the run's seed), after the same
scaling and PCA; classes are balanced by sample weights, as logistic regression balances them; the
calibration, threshold and review band are unchanged (`src/shiftguard/model.py`, `make_head` kind
`mlp`). These settings are fixed now and were not tuned on any run. Everything else is Amendment 45's
lag-1 protocol (labels bought and the candidate checked on the period just past): misses at ten false
alarms, Amendment 43's rule (`strat_k16`), price-aware DISCERN (`discern_w`), never update, update
always and the hindsight oracle. No practice run was made (a local timing run on CLEAR-10 was stopped
before it wrote anything); a single fit with the new head takes about six times as long.

**Test (family ZS, Holm over six, Wilcoxon over units of one category on one seed).** Fresh seeds:
M2AD lighting 8100-8104, M2AD views 8200-8204, the ten untouched Real-IAD categories 8300-8304.

1. to 3. The rule costs less than never updating on each of the three worlds (with logistic regression
   it did on all three in Amendment 45).
4. and 5. Price-aware DISCERN costs less than the rule on M2AD lighting and on M2AD views (as with
   logistic regression).
6. On Real-IAD the rule costs at most 2% more than price-aware DISCERN (with logistic regression the two
   were within 0.2%).

Supported if all six hold. Failure: any prediction not holding, reported as it falls. Reported beside
the tests, not tested: each policy's recovered share of the oracle's saving and harmful updates per
stream, next to Amendment 45's logistic-regression numbers (other seeds, so not paired).

**What this would and would not show.** Holding would show the policy ranking is not an artefact of a
linear head on these three worlds. It would not show anything about fine-tuned backbones, which need
GPU hours.
