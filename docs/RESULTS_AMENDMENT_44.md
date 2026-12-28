# Results of Amendment 44: what a label costs

Declared in docs/AMENDMENT_44.md before any run. Practice data chose `gain_k16` (deploy on any proven
gain; recovered share averaged over CLEAR-10 and WCS practice 0.336 against 0.180 for Amendment 43's
rule). Fresh seeds, misses at ten false alarms for every policy, a label priced at 0.1, 1 or 3 false
alarms. 200 streams per world and price; the test unit is one category on one seed (50 per world).
Analysis: results/amendment44/analysis.json.

**Verdict: not supported, 8 of 14 held.** (Corrected 28 Dec 2026: this line first said 7; the analysis file and the list below have always counted 8.)

Mean cost per stream (lower is better); "DISCERN" is the cheaper of its two budgets on that world and
price, chosen on the test data itself.

| World | label price | never update | rule | DISCERN (budget) | rule's labels | DISCERN's labels |
|---|---|---|---|---|---|---|
| M2AD lighting | 0.1 | 22,588 | 20,157 | 18,133 (large) | 218 | 1,362 |
| M2AD lighting | 1 | 22,559 | 20,087 | 19,130 (large) | 286 | 1,375 |
| M2AD lighting | 3 | 22,565 | 20,624 | 21,618 (small) | 417 | 591 |
| M2AD views | 0.1 | 29,436 | 25,575 | 23,613 (large) | 373 | 1,593 |
| M2AD views | 1 | 29,439 | 25,652 | 25,301 (large) | 445 | 1,576 |
| M2AD views | 3 | 29,438 | 26,276 | 28,435 (small) | 555 | 736 |
| Real-IAD, untouched categories | 0.1 | 6,931 | 6,016 | 5,900 (large) | 293 | 582 |
| Real-IAD, untouched categories | 1 | 6,933 | 6,092 | 6,459 (large) | 268 | 580 |
| Real-IAD, untouched categories | 3 | 6,932 | 6,495 | 7,124 (small) | 228 | 222 |

What held: at price 0.1 DISCERN is cheaper on both M2AD worlds (predicted, Holm p 0.002 and 0.012);
at price 3 the rule is cheaper than the better DISCERN on M2AD views and Real-IAD (Holm p 0.004 and
0.010); the rule costs less than never updating on M2AD views at every price and on M2AD lighting at
0.1. What failed: at price 3 on M2AD lighting the rule is cheaper on average (-995 per unit) but not
significantly (Holm p 0.09); against never updating, five of nine predictions fail although every mean
favours the rule. Those fail because the saving is lopsided: the rule costs a little more than never
updating on most single streams (on Real-IAD, 29 to 33 of 50 units) and saves a lot on a few.

**Where the comparison flips.** At a label price of 0.1 the larger DISCERN wins on M2AD by 10%; at 1
DISCERN leads by 1% to 5% on M2AD and the rule leads by 6% on Real-IAD; at 3 the rule leads everywhere
by 5% to 9%. With misses at ten false alarms, the crossover on M2AD lies between one and three false
alarms per label. This is mostly the label count: the rule buys a sixth to a half of DISCERN's labels,
and DISCERN does not adjust its budget to the price. Deploying on any proven gain (this amendment's fix
for caution) did not lower the cost on M2AD lighting (20,157 against 19,905 for Amendment 43's rule at
0.1) and lowered it by 2% to 3% on M2AD views.
