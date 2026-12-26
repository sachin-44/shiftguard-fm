# Amendment 36: the frozen buy rule on many-class decisions

Committed before any test run (one smoke unit on CLEAR-10, seed 99, full start, clean labels, checked
only that the code runs; its numbers are not analysed).

**Why.** Amendment 32's identity D(2q - 1) needs a two-way decision, and every stream so far asked a
two-way question. Amendment 34's rule bounds wins (only the candidate right) and losses (only the
deployed model right) separately, so it holds for any number of classes (`docs/THEORY.md`).

**Streams** (`src/shiftguard/mcstream.py`). The deployed model names one of all the stream's labels:
CLEAR-10's eleven (ten classes and background), the camera traps' and Snapshot Serengeti's ten sampled
labels. Same periods, prices and conditions as Amendment 34 (full start: 60% of the first period's
training images; small start: 400; clean or 25% wrong labels, a wrong label being another label drawn
uniformly). Head: the project's PCA + logistic regression, multinomial. Harmful: balanced accuracy over
all labels down by more than a point on the next period's test images.

**Policies.** The rule (Amendment 34's chosen variant, unchanged), never updating, updating every period
(200 labels), the plain statistical gate (200 + 120 holdout), DISCERN and ease.ml/ci (Amendment 34's
settings) and the hindsight oracle.

**Declared test** (family ZJ, Holm over twelve, Wilcoxon over ten fresh seeds each; CLEAR-10
4200-4209 run on the project's own machine, the camera traps 4300-4309 and Snapshot Serengeti
4400-4409 on GitHub's):

1. CLEAR-10: the rule costs at most 1% more than never updating (the margin used for CLEAR-10 since
   Amendment 32).
2-4. CLEAR-10: the rule costs less than updating every period, DISCERN and ease.ml/ci.
5-8. Camera traps: the rule costs less than never updating, updating every period, DISCERN and ease.ml/ci.
9-12. Snapshot Serengeti: the same four.

**Failure:** any prediction not holding, reported as it falls; without a prediction, the recovered share
of the oracle's saving, harmful updates and the plain gate.
