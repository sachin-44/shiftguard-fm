# Results of Amendment 41: the inspection win was the price, not the method

Declared in docs/AMENDMENT_41.md before any run. Fresh seeds (M2AD lighting 5000-5009, M2AD views
5100-5109, Real-IAD 5200-5209), 400 streams each, a miss priced at ten false alarms for every policy that
is told it. Analysis: results/amendment41/analysis_a41.json.

**Verdict: not supported, 0 of 6 predictions held.** Told the miss price, DISCERN and ease.ml/ci cost
less than Amendment 34's rule on both M2AD worlds (Holm p 0.012 to 0.029, 8 to 10 of 10 seeds) and tie
with it on Real-IAD (Holm p 1.0). The claim that the rule beats DISCERN on inspection data is withdrawn;
the Amendment 35 comparison gave DISCERN and ease.ml/ci a plain-error loss while the rule was told the
prices.

| World | never update | rule | DISCERN, priced | ease.ml/ci, priced | best possible |
|---|---|---|---|---|---|
| M2AD lighting | 22,416 | 19,878 | 17,869 | 17,787 | 14,392 |
| M2AD views | 28,479 | 24,777 | 23,578 | 23,191 | 18,565 |
| Real-IAD | 9,509 | 7,496 | 7,530 | 7,552 | 6,495 |

Mean cost per stream. Recovered share of the best saving: rule 0.32 / 0.37 / 0.67, priced DISCERN
0.57 / 0.49 / 0.66.

What still holds: the rule beats never updating on all three worlds, buys a quarter to a third of priced
DISCERN's labels (330 against 1,392 per stream on M2AD lighting) and makes fewer harmful updates than
priced DISCERN, priced ease.ml/ci and the best possible policy (0.18 against 0.73, 0.84 and 0.67 per
stream on M2AD lighting). It is too cautious: with misses priced its check bounds four counts separately
at a quarter of the level each, so it deploys later than it could. Amendment 43 tests a tighter check
and DISCERN's own check inside the rule.

The miss-price sweep (1, 3 and 30 false alarms) was stopped before it ran, to free runners for
Amendment 43; it has no result.
