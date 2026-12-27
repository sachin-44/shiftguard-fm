# Results of Amendment 46: let the system pick the check from the prices

Declared in docs/AMENDMENT_46.md before any run. Analysis: `buy_check.analyse46()`,
results/amendment46/analysis.json. 450 jobs on fresh seeds, label prices never used before (0.3, 1.5
and 5 false alarms; misses at 10), checks on the period just past.

**Verdict: 3 of 6 predictions held; not supported.** Picking by price (our rule when a label costs at
least 2 false alarms, price-aware DISCERN below) beat DISCERN alone on all three factory worlds, but was
not shown cheaper than our rule alone on M2AD and was dearer on Real-IAD.

| prediction (cost summed over the three prices) | mean difference | units where pick dearer | Holm p | held |
|---|---|---|---|---|
| M2AD lighting, pick cheaper than our rule | -1,981 (-3.2%) | 20 of 50 | 0.106 | no |
| M2AD lighting, pick cheaper than DISCERN | -3,704 (-5.9%) | 6 of 50 | <0.001 | yes |
| M2AD views, pick cheaper than our rule | -3,024 (-3.8%) | 23 of 50 | 0.106 | no |
| M2AD views, pick cheaper than DISCERN | -3,551 (-4.4%) | 7 of 50 | <0.001 | yes |
| Real-IAD new, pick cheaper than our rule | +904 (+4.8%) | 39 of 50 | <0.001, wrong way | no |
| Real-IAD new, pick cheaper than DISCERN | -2,008 (-9.2%) | 2 of 50 | <0.001 | yes |

## Mean cost per stream (200 streams each)

| world | label price | our rule | DISCERN, priced | picked | never update | oracle |
|---|---|---|---|---|---|---|
| M2AD lighting | 0.3 | 20,342 | 18,195 | 18,195 | 23,666 | 14,917 |
| | 1.5 | 19,968 | 20,134 | 20,134 | 23,664 | 15,373 |
| | 5 | 21,060 | 24,764 | 21,060 | 23,666 | 16,366 |
| M2AD views | 0.3 | 25,873 | 23,654 | 23,654 | 28,483 | 18,758 |
| | 1.5 | 26,216 | 25,412 | 25,412 | 28,479 | 19,450 |
| | 5 | 27,741 | 31,292 | 27,741 | 28,478 | 20,972 |
| Real-IAD new | 0.3 | 5,985 | 6,129 | 6,129 | 6,795 | 5,360 |
| | 1.5 | 6,097 | 6,857 | 6,857 | 6,794 | 5,485 |
| | 5 | 6,847 | 8,855 | 6,847 | 6,794 | 5,736 |

## What it means for the system

1. The crossover moves with the data: on M2AD lighting our rule already won at 1.5, and on Real-IAD it
   won at every price, including 0.3. One threshold on the label price cannot place it.
2. Our rule alone is the safer default: it was never significantly beaten by the pick and is far less
   sensitive to the label price (on M2AD lighting its cost moved by under 6% across the three prices; DISCERN's
   moved 36%). DISCERN alone is best only when labels are cheap and the world is like M2AD.
3. The shipped update check therefore defaults to our rule (`method="exact"`); price-aware DISCERN and
   the price pick stay available (`docs/UPDATE_CHECK.md`).
