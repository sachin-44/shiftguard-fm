# Results of Amendment 43: the buying decision adds nothing to the best known check on cost

Declared in docs/AMENDMENT_43.md before any run. Three variants were tried, no more: `strat`,
`strat_k16` and `dcheck`. Practice data (CLEAR-10 and WCS, misses priced at ten false alarms, seeds
100-102) chose `strat_k16`, the tighter exact check with priced stopping (recovered share averaged over
the two practice streams: strat_k16 0.186, strat 0.170, dcheck 0.051, Amendment 34's rule 0.020).
Test on fresh seeds, 400 streams per world, misses priced at ten false alarms for every policy.

**Verdict: not supported, 0 of 12 predictions held.**

| World | never update | chosen variant | A34 rule | DISCERN, priced | ease.ml/ci, priced | best possible |
|---|---|---|---|---|---|---|
| M2AD lighting | 22,896 | 19,601 | 19,374 | 17,992 | 18,005 | 14,484 |
| M2AD views | 29,985 | 25,552 | 25,589 | 23,483 | 23,765 | 18,698 |
| Real-IAD, earlier ten categories | 9,618 | 7,770 | 7,675 | 7,687 | 7,383 | 6,583 |
| Real-IAD, ten untouched categories | 6,701 | 5,845 | 5,832 | 5,925 | 6,114 | 5,318 |

Mean cost per stream. Price-aware DISCERN costs less than the chosen variant on both M2AD worlds
(Holm p 0.023 and 0.035, 10 and 9 of 10 seeds); on both Real-IAD worlds the differences are not
significant. The tighter check does not change the rule's cost against Amendment 34's (Holm p 1.0 on
every world). DISCERN's own check inside the rule (`dcheck`) lost on practice data and was not tested.

**What this says.** On cost, the decision layer adds nothing measurable over the best known check.
The rule is too cautious on M2AD: it deploys only when the lower bound on the saving pays for one
harmful update, while DISCERN deploys any candidate it can show is not worse. Where updates pay often
(the best possible policy updates 2.3 to 3.5 times per stream on M2AD) that caution costs 8 to 9%.

**What holds on every world.** The chosen variant buys 21% to 52% of priced DISCERN's labels (237
against 1,375 per stream on M2AD lighting), makes fewer harmful updates than priced DISCERN on three
of four worlds (0.24 against 0.83 on M2AD lighting; equal on the untouched Real-IAD categories), and
none of its 1,654 deployments had a negative gain on the pool it was judged on.
