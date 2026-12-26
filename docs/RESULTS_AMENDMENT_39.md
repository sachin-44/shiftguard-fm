# Results of Amendments 39 and 40: priced stopping, and two open non-image streams

Declared in docs/AMENDMENT_39.md and docs/AMENDMENT_40.md before any run. Family ZL: the chosen
priced-stopping rule (buy2, kappa 16) against never updating and against DISCERN, on six worlds, Holm
over twelve. Analysis: results/amendment39/analysis_runs.json.

**Verdict: not supported, 8 of 12 held.**

| World | buy2 vs never updating | buy2 vs DISCERN |
|---|---|---|
| M2AD lighting, M2AD views, Real-IAD | cheaper, Holm p 0.023 each | cheaper, Holm p 0.023 each |
| US census survey, California 2014-2023 | cheaper (-326 per seed), p 0.023 | tie (-1.4), p 1.0 |
| arXiv papers 2015-2024, one category at a time | cheaper (-302), p 0.023 | not shown (-22), p 0.39 |
| arXiv papers, every category at once | dearer (+42), p 0.25 | not shown (-85), p 0.055 |

Caution on the inspection rows: there DISCERN judged plain error while buy2 was told that a miss costs
ten false alarms; Amendment 41 shows that a price-aware DISCERN closes that gap. Those three "vs DISCERN"
wins are not evidence that the rule beats DISCERN. On the census and arXiv streams every error has the
same price, so those comparisons are like for like.

**The open streams (Amendment 34's rule, frozen, beside buy2).**

| World | never update | rule (A34) | buy2 | DISCERN | ease.ml/ci | best possible |
|---|---|---|---|---|---|---|
| census survey (120 streams) | 3,069 | 2,721 | 2,744 | 2,745 | 3,094 | 2,566 |
| arXiv, one category at a time (400) | 1,811 | 1,508 | 1,509 | 1,532 | 1,940 | 1,376 |
| arXiv, every category (40) | 4,371 | 4,485 | 4,413 | 4,498 | 4,499 | 4,229 |

Mean cost per stream. On both one-question-at-a-time streams the rule recovers about 70% of the best
possible saving (census 0.69 [0.52, 0.83], arXiv 0.70 [0.64, 0.75]); DISCERN recovers 0.65 and 0.64 at
about twice the labels (census 1,109 against 576 per stream) and with more harmful updates (0.19 against
0.12 per stream). None of the rule's 269 deployments on these two streams had a negative gain on the
judged pool. With every category at once (ten classes) no gate beats never updating; this is the
many-class weakness already seen in Amendments 36 and 38.
