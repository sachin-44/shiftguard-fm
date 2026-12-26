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
