# Searching for a stronger question (after Amendment 44)

Written before any number below was computed.

## Candidates

1. **Which streams are worth maintaining at all, told early.** In Amendment 44 the rule costs a little
   more than never updating on most single streams and saves a lot on a few. Claim: a cheap early signal
   picks the streams worth maintaining, so a fleet spends labels only there. Closest work: VAPA
   (portfolio allocation of a labelling and retraining budget, Prakasa, Zenodo, Nov 2026; simulated
   models only, label audits found almost never worth buying), CARA (Mahadevan and Mathioudakis),
   Zliobaite et al. 2015 (when is it worth updating), RAR (Sadeghian et al. 2026), budget-aware IoT
   labelling (Azizi et al. 2026; one stream). Open: real streams, a declared early signal, and its value
   against a rule that already stops buying after one check.
2. **Price-blind comparisons of update policies pick the wrong winner.** Claim: on real streams, the
   ranking of update policies changes once misses and labels are priced the same for every method.
   Closest work: real-time evaluation of online continual learning (Ghunaim et al., CVPR 2023; rankings
   flip when compute is counted), computationally budgeted continual learning (Prabhu et al. 2023),
   Wild-Time (Yao et al. 2022), an empirical study of retraining policies (Dasari 2026; no label or
   harm prices, tabular). Likely first attack: tautology (a method not told the price loses).
3. **Is any guarded rule on the cost-versus-labels frontier?** Claim: across label budgets, the rule
   and DISCERN trace one frontier, and a price picks the point. Weakest; likely seen as tuning.

## Kill test for candidate 1 (ceiling first), fixed before computing

The rule already stops buying after a check whose upper bound cannot pay. So the most any triage can
add is the rule's excess cost on streams where nothing could be gained. On every existing stream,
compute (a) the rule as run, (b) a perfect triage: the rule on streams whose hindsight oracle saves at
least 1% over never updating, never updating elsewhere. If (b) is less than 3% cheaper than (a) on
every world, triage cannot matter and the candidate is dropped. If it survives, (c) test a label-free
signal available at the first decision (the predicted error rise, ATC, already logged): its Spearman
correlation with the oracle saving per stream must be at least 0.3 on both practice worlds, or the
label-free version is dropped.

For candidate 2, the kill test: re-price existing runs offline (exact for policies that ignore prices)
and count ranking flips among policies that are all told the prices. If the only flips involve
policies that ignore the prices, the claim is a tautology and the candidate is dropped.

## Results

**Candidate 1, ceiling.** Perfect triage (the rule only on streams whose hindsight oracle saves at
least 1%, never updating elsewhere) against the rule as run:

| World | streams | worth maintaining | rule | perfect triage | gain |
|---|---|---|---|---|---|
| practice CLEAR-10 | 36 | 25% | 165.8 | 159.6 | 3.7% |
| practice WCS | 36 | 36% | 877.9 | 863.7 | 1.6% |
| CLEAR-10 | 280 | 35% | 270.2 | 263.0 | 2.6% |
| WCS | 280 | 39% | 760.5 | 754.2 | 0.8% |
| Snapshot Serengeti | 280 | 45% | 927.4 | 929.7 | -0.3% |
| census | 120 | 59% | 2,720.9 | 2,723.2 | -0.1% |
| arXiv | 400 | 66% | 1,507.6 | 1,506.3 | 0.1% |
| M2AD lighting | 400 | 86% | 19,600.9 | 19,575.2 | 0.1% |
| M2AD views | 400 | 93% | 25,551.8 | 25,524.2 | 0.1% |
| Real-IAD | 400 | 67% | 7,770.0 | 7,627.8 | 1.8% |
| Real-IAD, untouched | 400 | 42% | 5,844.6 | 5,712.4 | 2.3% |

Only practice CLEAR-10 passes the 3% bar, so the test goes on to (c). The rule already stops after one
check that cannot pay, so even a triage that knows the future saves at most 3.7%.

**Candidate 1, label-free signal.** Spearman correlation between the predicted error rise at the first
decision (logged by the drift gates) and the oracle saving per stream: 0.25 on practice CLEAR-10 (only
16 of 36 streams have it; p 0.35) and 0.58 on practice WCS. Below 0.3 on CLEAR-10: **dropped.**

**Candidate 2, from existing runs.** The ranking flips found so far (Amendments 41 and 44) all involve a
policy that ignores the price that changed: DISCERN and ease.ml/ci without the miss price (Amendment
41), and DISCERN, which never uses the label price (Amendment 44). Among policies that use every price,
no flip has been observed. By the rule fixed above, the claim is a tautology: **dropped.**

**Candidate 3** was ranked last before any test and is not run: a frontier traced by sweeping DISCERN's
budget is a tuning result, and Amendment 44 already shows its outline.

**Conclusion.** None of the three candidates survives. No question built on what exists here has
main-conference potential that this search could find.

## Second, wider round (requested 26 Dec, 19:59 UTC)

Written before any number of this round was computed.

**An odd pattern in our own runs.** In Amendment 43 on M2AD lighting, 94 of the rule's 324 deployments
were counted harmful, although every one of them made fewer (priced) errors on the pool it was judged
on. The pool is period t-1's unlabelled images; harm is a fall of more than one point of balanced
accuracy on period t's test images. Two causes are possible: the gain does not carry to the next period
(time), or the gate certifies the priced error while harm is judged by balanced accuracy (metric).

**Kill test A (the transfer gap), thresholds fixed now.** For each world, take the rule's first
deployment in each stream (its previous model is the starting model, whose next-period error never
updating logs). Split those first deployments into: next-period priced error worse (time), next-period
priced error better but balanced accuracy down more than a point (metric), and neither. Candidate T
(a promotion guarantee that carries to the next period) survives if, on at least two worlds, at least
10% of first deployments have worse next-period priced error. Candidate M (certify every class, or the
harm criterion itself) survives if, on at least two worlds, at least 10% of first deployments fall in
the metric case.

**Kill test B (shared drift across categories).** Within a world, seed and condition, take each
category's hindsight-oracle choice to update at each period. Candidate S (one shared check for many
deployed models) survives if the mean pairwise agreement in when the oracle updates, beyond what
independent categories with the same update rates would give (Cohen's kappa), is at least 0.2 on at
least two worlds.

**Kill test C (candidate T: check on the period that will be served), fixed before running.** Practice
seeds 100-102 only: CLEAR-10's three practice labels and M2AD lighting's ten categories, misses at ten
false alarms. Two protocols for every policy alike: the labels on offer and the check come from the
previous period's images (as in every run so far, `lag1`) or from the period about to be served
(`lag0`). T survives if, on M2AD lighting, the lag-0 rule (Amendment 43's) has at most half the share of
first deployments that are worse on the next test images and costs at least 3% less than the lag-1
rule, and on CLEAR-10 costs at most 2% more. If T survives, the question becomes whether a guarantee can
be stated for the served period when its labels come late, and that needs its own declaration.
