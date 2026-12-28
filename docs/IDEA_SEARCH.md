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

### Results of kill tests A and B

**A, first deployments of the rule (Amendment 34's rule; Amendment 43's on the inspection worlds):**

| World | first deploys | worse next period | better, balanced accuracy down | transfer (median next gain / pool gain) |
|---|---|---|---|---|
| CLEAR-10 | 58 | 21% | 16% | 0.68 |
| WCS | 79 | 14% | 32% | 0.64 |
| Serengeti | 98 | 2% | 29% | 1.00 |
| census | 61 | 3% | 18% | 0.96 |
| arXiv | 134 | 1% | 48% | 1.03 |
| M2AD lighting | 142 | 30% | 13% | 0.64 |
| M2AD views | 223 | 35% | 18% | 0.36 |
| Real-IAD | 222 | 27% | 15% | 0.25 |
| Real-IAD, untouched | 157 | 36% | 15% | 0.06 |

Every one of these deployments had a positive gain on the pool it was judged on. T and M both pass
their 10% bar. Where a period is a year (Serengeti, census, arXiv) the gain carries almost fully; where
a period is a new lighting, view or camera, much of it does not. M's cost effect is small at the
declared prices: removing every harmful update would save 25 per harmful update, under 1% of the cost
per stream on the inspection worlds.

**B, shared drift.** Cohen's kappa for when the oracle updates, between categories of one world on the
same seed and condition: 0.05 to 0.12 on all nine worlds; Spearman correlation of pool gains between
categories: -0.15 to 0.28. Below 0.2 everywhere: **S dropped.**

### The candidate list (second round)

Read in full: DISCERN (earlier). Read through a full-text summary: RAR, CARA, VAPA, SBS (forward-gated
replacement), change envelopes, reliability under temporal shift, an empirical retraining-policy study,
budget-aware IoT labelling. Known from earlier reading, abstracts only now: positive-congruent training
(Yan et al. 2021), tracking the risk of a deployed model (Podkopaev and Ramdas 2022), weighted conformal
prediction (Tibshirani et al. 2019), PAC prediction sets under covariate shift (Park et al. 2022),
ATC (Garg et al. 2022), agreement on the line (Baek et al. 2022).

| # | Candidate | Closest work | Main conf. | Course | Status |
|---|---|---|---|---|---|
| T | A promotion check for the period to be served; past-pool certificates mislead under condition shifts | DISCERN, change envelopes, Podkopaev and Ramdas, weighted conformal | low to medium | high | kill test C running |
| M | Gates certify priced error; harm is judged by balanced accuracy; certify both | positive-congruent training, DISCERN (any loss) | low | medium (a flaw in our own evaluation) | passes A; small cost effect |
| L | Label-free gate from foundation-model features (agreement, ATC) | ATC, agreement on the line, GDE | medium | medium | not run: needs model outputs we did not keep |
| D | Checks with late or wrong verification labels | noisy-label evaluation | low | low | not run |
| R | Rollback with a guarantee after a harmful update | RAR, SBS | low | low | overlaps T |
| 1 | Which streams are worth maintaining | VAPA, CARA | low | low | dropped |
| 2 | Price-blind comparisons pick the wrong winner | Ghunaim et al. 2023, Prabhu et al. 2023 | low | medium | dropped (tautology) |
| 3 | Cost-versus-labels frontier | DISCERN | low | low | not run |
| S | One shared check for many deployed models | VAPA | low | low | dropped |

### Result of kill test C

| Practice world | protocol | rule | DISCERN, priced | never update | best possible | rule's first deploys worse next period |
|---|---|---|---|---|---|---|
| M2AD lighting (120 streams) | lag 1 | 19,778 | 17,984 | 22,475 | 14,279 | 34% |
| M2AD lighting | lag 0 | 18,033 | 14,662 | 22,475 | 12,940 | 4% |
| CLEAR-10 (36 streams) | lag 1 | 1,173 | 1,193 | 1,221 | 1,036 | 44% (9 deploys) |
| CLEAR-10 | lag 0 | 1,156 | 1,217 | 1,221 | 1,045 | 25% (8 deploys) |

T passes all three bars (worse-next share 34% to 4%, rule 8.8% cheaper on M2AD, CLEAR-10 1.5% cheaper).
It is a protocol result for every policy: price-aware DISCERN gains more from it (18.5%) than the rule.
Declared and run as Amendment 45. Its main-conference potential is low (checking on the served
condition is expected to help); its value is for the course: a measured, large, honest correction to
how every earlier stage of this project evaluated updates.

### Conclusion of the second round

Ten candidates listed; S dropped; T survives its kill test and goes to a declared test; M is real (15%
to 48% of first deployments counted harmful only because balanced accuracy fell while the priced error
improved) but costs under 1% at the declared prices; L, D and R not run. None has main-conference
potential on what exists here. T and M are worth course marks.

## Third round: the three ideas left untested (requested 27 Dec, 19:36 UTC)

Papers checked first. D: evaluating classifiers on test labels with known noise (Lam and Stork, IJCAI
2003, abstract) and label errors that reorder benchmark rankings (Northcutt et al. 2021, abstract): a
correction for known symmetric noise is old; nobody we found applies it inside a priced update check.
R: continuous monitoring of risk violations under unknown shift (Timans et al. 2025, read through a full
summary) flags when a deployed model breaks a risk level but leaves updating and rollback to future
work; industry write-ups describe rollback without a guarantee. L: label-free selection of foundation
models under shift (Larrea et al., Aug 2026, abstract: ranks candidate models without target labels,
Spearman up to 0.94 on chest X-rays) and ATC, agreement on the line (earlier). None compares a refit
candidate with the deployed model on the next period without labels inside a priced stream.

Every kill test below is fixed before any number is computed. Existing runs: Amendment 45 (fresh seeds,
both protocols), which no earlier kill test used.

**Kill test D (wrong labels).** Every stream already runs twice, once with clean bought labels and once
with 25% of them flipped. Under symmetric flips the measured gain of a candidate on the disagreement
items shrinks by 1 - 2 x 0.25 = 0.5 but keeps its sign, so the rule's check stays valid and only loses
power; a check told the flip rate could win the power back. Measure, for the rule, the saving against
never updating in the flipped condition as a share of the saving in the clean condition, per world, at
lag 1. D survives if the flipped condition keeps at most 70% of the clean saving on at least two of the
three inspection worlds (room worth a correction). Main-conference value also needs price-aware DISCERN
to lose as much or more.

**Kill test R (rollback), ceiling first.** For the rule's first deployment on each stream, the model it
replaced is the original model, whose cost every period is the never-update row. If that first
deployment was harmful, a perfect rollback at the start of the next period would pay the never-update
cost from then until the rule's next deployment, whenever that is lower. Sum that saving over streams as
a share of the rule's total cost, per world, at lag 1. Later harmful deployments are not covered; their
count is reported beside it. R survives if the ceiling is at least 3% on at least two of the three
inspection worlds, since a real rollback rule would get perhaps half of it.

**Kill test L (label-free gate), practice data only.** On the practice seeds (100-102) of M2AD lighting
and CLEAR-10, at every period where the rule refits a candidate, score the candidate and the deployed
model on the served period's unlabelled items with average-threshold confidence (ATC, threshold set on
each model's own labelled training data) and take the difference as the label-free estimate of the
gain. L survives if its Spearman correlation with the true gain on the served period's test items is at
least 0.5 on both worlds and it gets the sign right on at least 75% of candidates whose true gain is
more than 1 point either way.

### Results of the third round

**D, wrong labels: dropped.** Share of the rule's clean-label saving (against never updating) kept when
25% of bought labels are flipped, Amendment 45 lag 1: M2AD lighting 1.39, M2AD views 0.72, Real-IAD new
1.61 (bar: at most 0.70 on two of three). The flipped condition did not cost the rule its savings on any
factory world. Outside the bar, arXiv kept only 0.29 (DISCERN 0.52), census 0.67; at lag 0 the factory
shares were 1.28, 0.76 and 0.73.

**R, rollback: dropped.** Ceiling of a perfect rollback of harmful first deployments, as a share of the
rule's cost, lag 1: M2AD lighting 0.55%, views 0.07%, Real-IAD new 0.13%, census 0.02%, arXiv 0.01%
(bar: 3% on two of three). First deployments are 16 of 40, 29 of 76 and 24 of 42 of the harmful
updates on the factory worlds, so even covering all of them would stay near 1%. Most harmful updates
(judged by balanced accuracy) cost little in the declared prices, as candidate M already showed.

**L, label-free gate: dropped.** On M2AD lighting practice seeds (30 jobs, 219 candidates), the ATC
estimate of the candidate's gain correlated -0.24 with the true gain on the served period (clean
labels -0.32, flipped -0.26) and got the sign right on 36% of the 203 candidates whose true gain was
more than 1 point either way (bar: correlation at least 0.5 and sign right on 75%, on both worlds).
The label-free estimate points the wrong way more often than not: a candidate refit on the new
condition looks less confident there than the deployed model while being more accurate. The CLEAR-10
half was stopped once M2AD lighting failed, since the bar needs both. True gain here is measured on the
served period's unlabelled training-split items (the same items the estimate sees), not its test split.

**Conclusion of the third round.** All three fail their kill tests. Across three rounds, fourteen
candidates: one (T, checking the period that will be served) passed and was tested on fresh seeds
(Amendment 45, 6 of 8); none has main-conference potential on the data and compute available here.

## Fourth round (requested 28 Dec 2026, 17:00 UTC: aim for a main-conference result by Jan 31)

Prior work searched first (28 Dec): DISCERN's own limitations section says it does not cover a
deployment distribution other than the audited pool ("Under distribution shift there is no fixed
Delta to certify"; its drift guarantee is for a weighted average over the stream), and names live
traffic as future work. Mondal et al. (arXiv 2609.32267) certify releases when evaluator errors drift,
by betting on current trusted labels; they do not reweight past labels to a new input distribution or
compare two models on their disagreements. Importance-weighted validation under covariate shift is old
(Sugiyama et al., IWCV, 2007) and weighted conformal prediction (Tibshirani et al. 2019) gives coverage
under covariate shift, but neither is applied to a candidate-versus-deployed comparison on
disagreements with a priced deploy decision. Test & Roll (Feit and Berman 2019) gives the
profit-maximising size of a test before rolling out; it is the obvious prior work for any priced
stopping theorem here.

| # | Candidate | Closest work | Kill test |
|---|---|---|---|
| W | Certify the update for the period it will serve, from labels on the period just past, by reweighting the labelled disagreements to the served period's disagreements (both sets known without labels) | DISCERN (limitation), IWCV, weighted conformal, Mondal et al. | below |
| V | The value of a check's labels is mostly as training data (DISCERN's edge is label volume) | Amendment 44's note; active learning under drift | after W |
| P | A priced stopping theorem: when a horizon-priced fixed-look rule beats an anytime-valid one | Test & Roll; Bayesian sequential testing | alongside, proof checked by simulation |

**Kill test W, fixed before any run.** Why W matters: on the factory worlds 27% to 36% of the rule's
first deployments made the next period worse (candidate T); checking on the served period fixed much of
it (Amendment 45) but needs that period's labels in time. W asks whether unlabelled items of the coming
period, which arrive before its labels, are enough. Runs: Amendment 45's lag-1 protocol with diagnostic
columns only (sub `design45_lag1_wdiag`, no decision changes), practice seeds 100-102, all ten
categories, on M2AD lighting and M2AD views (60 jobs). For every candidate the rule refits, record the
true gain on the served period's unlabelled training-split items (`w_true`, priced, miss 10) and three
estimates from the same 160 labelled past disagreements: `w_unw` (past share), `w_dsc` (served share,
unweighted mean) and `w_iw` (served share, importance-weighted mean), plus the weights' effective sample
size as a share of the probe (`w_ess`). Among candidates whose true gain is more than 0.01 either way,
W passes only if, on both worlds: (1) `w_iw` gets the sign right at least 10 points more often than
`w_dsc`; and (2) the median `w_ess` is at least 0.2. Otherwise W is dropped and recorded here.

**Kill test V, fixed before any run.** Question: is DISCERN's edge over our rule on M2AD mostly the
extra labels it buys being used to train later candidates, rather than its check? Runs: Amendment 45's
lag-1 protocol, misses at ten false alarms, practice seeds 100-102, all ten categories, M2AD lighting and
M2AD views (sub `killv`, 60 jobs), with four policies: our rule (`strat_k16`) and price-aware DISCERN
(`discern_w`), each as run so far (check labels also train later candidates) and with `reuse: false`
(check labels used only for the check). V passes on a world if DISCERN's mean cost advantage over the
rule without reuse is at most half its advantage with reuse (or DISCERN is no longer cheaper); it passes
only if it passes on both worlds. If V fails, it is dropped. If it passes, the finding is that the
check's labels are worth more as training data than as evidence, and the next candidate is a rule that
prices labels for what they add to the candidate.

**Result of kill test W: dropped.** Practice seeds 100-102, 60 jobs (`scripts/idea_kill_w.py`,
results/idea_search/kill_w.json). Share of candidates whose served-period gain got the right sign,
among those with a true gain above 0.01 either way and a weighted estimate:

| world | candidates | past share (rule) | served share, unweighted | served share, weighted | median ESS |
|---|---|---|---|---|---|
| M2AD lighting | 196 | 80.1% | 80.1% | 78.6% | 0.27 |
| M2AD views | 287 | 70.4% | 70.4% | 68.6% | 0.18 |

Reweighting the labelled past disagreements towards the served period's disagreements got the sign
right slightly less often on both worlds (bar: 10 points more), and on views the weights kept under a
fifth of the probe's effective size (bar: 0.2). The rank correlation with the true gain rose a little
on lighting (0.75 to 0.76) and fell on views (0.60 to 0.54). Using the served period's disagreement
share instead of the past one changes no sign by construction and raised the correlation on both worlds.
Reading: on these worlds the past labels' estimate of the per-disagreement gain is mostly right in
sign; what goes wrong on the served period is not fixed by reweighting inputs in the frozen feature
space.

**Prior work found for P (28 Dec).** Digalakis, Pérignon, Saurin and Sentenac, *The Challenger: When Do
New Data Sources Justify Switching Machine Learning Models?* (arXiv 2512.18390): a sequential switch,
discard or continue decision for a challenger trained on a growing sample, with costs per sample,
retraining and switching, an optimal evaluation time of order T^(1/(1+alpha)) under a power-law
learning curve, near-oracle regret for a T^(2/3) stopping scale, and a look-ahead rule. With Test &
Roll, this leaves little that is new in a priced stopping theorem for one candidate; P stays a side
result at most.

**Result of kill test V: dropped.** Practice seeds 100-102, 60 jobs, 120 streams per world
(`scripts/idea_kill_v.py`, results/idea_search/kill_v.json). Mean cost per stream:

| world | rule | rule, no reuse | DISCERN | DISCERN, no reuse | never | oracle | DISCERN's lead with / without reuse |
|---|---|---|---|---|---|---|---|
| M2AD lighting | 19,760 | 19,891 | 17,854 | 18,389 | 22,487 | 14,278 | 1,907 / 1,502 |
| M2AD views | 25,578 | 25,837 | 23,579 | 24,969 | 28,974 | 18,575 | 1,999 / 868 |

Keeping DISCERN's check labels out of training cut its lead by 21% on lighting and 57% on views (bar:
at least half on both). So label volume explains part of the lead on views and little of it on
lighting, where DISCERN still buys six times as many labels as the rule and deploys on a weaker test.
DISCERN's edge is mostly its decision, not its labels as training data.

## Candidate B: a benchmark for deciding model updates under real shift (declared 28 Dec, after W and V)

**Claim.** No public benchmark scores update policies (keep, buy labels, refit, check, deploy) on real
time- or condition-ordered image streams under a declared price for misses, false alarms, labels and
harmful updates, against a hindsight oracle, with label delay as an axis. ShiftGuard's harness already
does this on seven worlds (VisA simulated; M2AD lighting and views; Real-IAD new categories; CLEAR-10;
WCS camera traps; Snapshot Serengeti; census and arXiv as non-image controls), with ten policies
including DISCERN, ease.ml/ci, RAR, UPF and CARA.

**Prior work searched (28 Dec, three wordings).** OCRR (arXiv 2605.03153; text intent streams, recovery
after corrections, no prices or oracle); Dasari, *When to Retrain* (arXiv 2608.19488; tabular, labels
assumed immediate, no label prices, no oracle, names label delay as future work); InCLAD (arXiv
2610.15032; task-incremental anomaly detection, no deploy decision, no prices); Continual-MEGA (arXiv
2506.00956; continual anomaly detection); Wild-Time and CLEAR (temporal shift benchmarks for learning
methods, not for deploy decisions). None scores deploy decisions under prices against an oracle.

**Kill test B, fixed now.** Two parts were computed from existing result files before this declaration
and are stated as such: (B2) headroom: at lag 1 the best of ten policies recovers at most 75% of the
oracle's saving on at least three of the five Amendment 45 worlds; seen: 59%, 56%, 60%, 72%, 73% (pass);
(B3) the best policy changes with the label price or the label delay; seen: price-aware DISCERN best at
a label price of 0.1, our rule best at 3 (Amendment 44), and the gap between checked and unchecked
updating shrinks at lag 0 (pass). The untested part: (B4) a fresh, strict review of the benchmark's case
(no access to our earlier ratings; given the claims, the evidence and the closest papers; asked for
reasons to reject) scores it at least 6 of 10 for the NeurIPS Datasets and Benchmarks track. Below 6,
B is dropped as a main-conference route and kept only as the course system's evaluation.

**Result of kill test B: dropped as a main-conference route.** A fresh reviewer (a separate session
with no access to our earlier ratings, given the summary above and asked for reasons to reject, 12 web
searches) scored it 4 of 10 for the NeurIPS Datasets and Benchmarks track (bar: 6) and 2 to 3 of 10 as
a main-track paper. Its main reasons: the leaderboard is set by prices we declared (the ranking flips
inside the swept range); the oracle is bounded by our own candidate generator, so "headroom" is not
what is achievable; frozen heads only; the two flagship real-shift sets cannot be redistributed; lag 0
borders on training on the served period; and closer 2026 work than we had found (Drift2Act, arXiv
2603.08578, prices labels and models label delay with rollback and retrain actions on WILDS and
DomainNet streams; DARE, arXiv 2611.10313; CARA's own hindsight oracle). Its estimate with every
suggested change (price-free frontiers, real backbone updates on GPU, gradual-drift streams, a
maintained package with hidden test streams): 6 to 7 on that track, and main track unrealistic without
a method or theorem that beats DISCERN. The review is kept in docs/REVIEW_2026-12-28_benchmark.md.

## Candidate K: more than one candidate per period (declared 28 Dec, after the review of B)

**Why.** The review of B pointed out that every result so far, the oracle's included, uses one
candidate per period (a refit on every label bought so far). On the factory worlds a period is a new
condition, so a candidate trained on the newest labels only might fit the next condition better than
one that mixes all earlier conditions. If a second, cheap candidate often beats the usual one, a check
that picks between candidates on their disagreements could beat DISCERN's single-candidate check. Prior
work for picking among candidates with few labels: Okanovic et al. (AISTATS 2025), consensus-driven
active model selection (arXiv 2507.23771); for retraining windows: Amendment 37's window variant and
the concept-drift literature on window size.

**Kill test K (ceiling first), fixed before any run.** Amendment 45's lag-1 protocol with diagnostic
columns only (sub `design45_lag1_kdiag`), practice seeds 100-102, all ten categories, M2AD lighting and
views (60 jobs). For each candidate the rule refits, record the true priced gain on the served period's
unlabelled items of the usual candidate (`k_cum`) and of a window candidate built from the first
period's images plus this period's labels only (`k_win`). K passes only if, on both worlds, the mean of
max(k_cum, k_win) exceeds the mean of k_cum by at least 30% of the mean of |k_cum|. Otherwise dropped.

**Result of kill test K: dropped.** 59 of 60 practice jobs (the last, an M2AD views job, cannot change
the lighting result; `scripts/idea_kill_k.py`, results/idea_search/kill_k.json). True priced gain per
item on the served period, mean over the candidates the rule refit:

| world | candidates | usual candidate | window candidate | better of the two (hindsight) | window better | lift |
|---|---|---|---|---|---|---|
| M2AD lighting | 203 | -0.276 | -0.264 | -0.155 | 21% | 15% |
| M2AD views | 291 | 0.133 | 0.123 | 0.339 | 30% | 33% |

Even picking the better candidate with hindsight lifts the gain by 15% of its size on lighting (bar:
30% on both worlds). A second candidate trained on the newest labels only is no better on average than
the usual one, and is better in a fifth to a third of periods. Note: on lighting at lag 1 the usual
candidate's mean gain on the served period is negative; checks matter there because most candidates
would make the next lighting worse.

**P, the stopping theorem: not pursued beyond a check of what it could add (28 Dec).** The statement
we could prove is that any check whose stopping does not depend on the stakes (deployment value over
the periods left, divided by the label price), as DISCERN at a fixed level and tolerance does, has
excess cost over the best priced rule that grows without bound as that ratio goes to zero (it buys
labels when nothing is worth checking) or to infinity (it stops at a sample size that does not grow
with the stakes, where the best rule's grows like the ratio to the power 2/3). Both halves are known:
the first is the reason for Test & Roll (Feit and Berman 2019), the second is the T^(2/3) scaling in The
Challenger (arXiv 2512.18390) and in Bayesian sequential testing. Predicting Amendment 44's crossover
(one to three false alarms per label on M2AD) from it would need the distribution of per-disagreement
gains fitted on the same runs, so it would not be a test. It stays a remark, not a contribution.

## State after round 4 (28 Dec, 22:00 UTC)

Five more candidates (W, V, P, B, K) were tried and dropped, each against a bar written before its
runs or, for B, a fresh strict review (4/10 benchmarks track, 2-3/10 main track). On the data and the
free CPU runners available, no candidate beats price-aware DISCERN at ordinary label prices or opens a
question that 2026 work has not reached. The routes left need decisions that are the user's: GPU hours
for updates of the backbone itself (where an update can gain and harm far more than a refit head), and
datasets with slow real drift, many periods and real label delays.

## Candidate C: slow real drift over many periods (CaMiT, declared 28 Dec before any run on it)

**Why.** Every real-shift world so far is either a single condition change (M2AD, Real-IAD) or ten
periods of everyday photos (CLEAR-10). Slow drift over many periods is the setting where checking an
update before deploying should matter most often, and the review of B named it as missing. CaMiT
(docs/DRIFT_DATASETS.md) gives 17 years (2007-2023) of photos of 190 car models with the authors'
DINOv2 ViT-S features (CC BY-NC-SA 4.0, not gated; features pulled by the `camit-features` workflow).
Base `a50_camit` (params.yaml): a fixed sample of 4,000 training and 1,000 test images a year; one
stream per car model against every other image; practice models fiat_500, skoda_fabia, nissan_gtr (the
11th to 13th most frequent); the ten most frequent kept for a later fresh-seed test.

**Kill test C, fixed now.** Amendment 45's lag-1 protocol with misses at ten false alarms (sub
`design45_lag1`), practice seeds 100-102, the three practice models (9 jobs, 36 streams). C passes if
(1) our rule recovers at least 25% of the hindsight oracle's saving over never updating, and (2) our
rule's mean cost is at most price-aware DISCERN's. If both hold, a fresh-seed amendment on the ten
test models follows; if (1) holds and (2) fails, CaMiT joins as a world but does not change the
comparison with DISCERN; if (1) fails, CaMiT is reported and not pursued.
