# Results of Amendment 42: buying 25 labels a period instead of 50

Declared in docs/AMENDMENT_42.md before any run. Practice data chose `s25` (25 training labels a period,
no waiting) over the two waiting variants and Amendment 34's rule (recovered share averaged over CLEAR-10
and WCS practice: s25 0.148, double wait 0.049, linear wait -0.097, Amendment 34 -0.092). Fresh seeds;
family ZN, Holm over eleven. Analysis: results/amendment42/analysis_runs42.json.

**Verdict: not supported, 5 of 11 held.**

| World | never update | 25-label rule | A34 rule | DISCERN | best possible | prediction |
|---|---|---|---|---|---|---|
| CLEAR-10, DINOv2 | 297.0 | 267.1 | 270.8 | 326.6 | 246.9 | non-inferior to never: held; beats A34: no |
| CLEAR-10, CLIP, one class | 126.1 | 124.1 | 130.2 | 186.5 | 114.0 | non-inferior: no (p 0.81); beats A34: held |
| CLEAR-10, CLIP, every class | 294.1 | 299.2 | 305.1 | 352.4 | 276.8 | both no |
| arXiv, every label | 4,395.7 | 4,485.2 | 4,496.7 | 4,464.7 | 4,232.1 | both no |
| WCS camera traps | 825.4 | 767.6 | 742.1 | 742.8 | 693.8 | beats never: held |
| Snapshot Serengeti | 1,043.0 | 958.1 | 963.3 | 963.5 | 915.2 | beats never: held |
| Real-IAD (misses priced) | 9,693.9 | 7,649.6 | 7,665.7 | n/a | 6,609.6 | beats never: held |

Mean cost per stream (DISCERN here judges plain error; on Real-IAD it is not price-aware, so it is left
out). Halving the purchase cuts labels by 20% to 40% and helps where there is little to gain (CLIP one
class at a time: the rule now costs less than never updating on average, though not significantly),
but it does not fix the every-label streams, and on WCS it recovers less of the best saving (0.44 against
0.63 for Amendment 34's rule). Buying fewer labels gives worse candidates where updates do pay.
