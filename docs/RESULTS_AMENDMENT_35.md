# Amendment 35 results: the frozen buy rule on inspection data, with misses priced

Generated from the fresh-seed runs declared in docs/AMENDMENT_35.md before they ran. A missed defect costs 10, a false alarm 1. Unit: the seed (mean over ten categories and four conditions); Wilcoxon signed-rank, Holm over twelve.

**All 12 declared predictions held (each Holm p = 0.023, 10 of 10 seeds); the amendment is supported.** Both point predictions held: recovered share at least 0.25 on every world, and no deployment (0 of 1,449) had a negative true saving on the images it was judged on.

| World | Rule minus | Mean per seed | Seeds rule higher | Holm p |
|---|---|---|---|---|
| M2AD, ten illuminations | Never update | -2972.2 | 0 of 10 | 0.023 |
| M2AD, ten illuminations | DISCERN gate | -3983.7 | 0 of 10 | 0.023 |
| M2AD, ten illuminations | ease.ml/ci gate | -3151.2 | 0 of 10 | 0.023 |
| M2AD, ten illuminations | RAR | -4368.1 | 0 of 10 | 0.023 |
| M2AD, twelve camera views | Never update | -4034.6 | 0 of 10 | 0.023 |
| M2AD, twelve camera views | DISCERN gate | -4081.2 | 0 of 10 | 0.023 |
| M2AD, twelve camera views | ease.ml/ci gate | -2832.7 | 0 of 10 | 0.023 |
| M2AD, twelve camera views | RAR | -2502.0 | 0 of 10 | 0.023 |
| Real-IAD, five cameras | Never update | -2327.2 | 0 of 10 | 0.023 |
| Real-IAD, five cameras | DISCERN gate | -2692.5 | 0 of 10 | 0.023 |
| Real-IAD, five cameras | ease.ml/ci gate | -2341.9 | 0 of 10 | 0.023 |
| Real-IAD, five cameras | RAR | -2916.2 | 0 of 10 | 0.023 |

## M2AD, ten illuminations (400 streams)

| Policy | Mean cost per stream | Recovered share of the oracle's saving | Harmful updates per stream | Labels per stream |
|---|---|---|---|---|
| Hindsight oracle | 14627.8 | 1 | 0.625 | 464 |
| Buy rule, misses priced (A34, frozen) | 19891.7 | 0.36 [0.31, 0.42] | 0.208 | 365 |
| Buy rule with priced stopping (A39) | 20547.6 | 0.28 | 0.168 | 286 |
| Same rule ignoring the prices (ablation) | 24649.0 | -0.22 | 0.930 | 738 |
| A32 rule (frozen) | 24451.5 | -0.19 | 0.722 | 500 |
| DISCERN gate | 23875.5 | -0.12 | 1.582 | 1198 |
| ease.ml/ci gate | 23042.9 | -0.02 | 1.635 | 1820 |
| Never update | 22863.9 | 0.00 | 0.000 | 0 |
| RAR | 24259.8 | -0.17 | 0.915 | 2389 |
| Plain statistical gate | 24567.9 | -0.21 | 0.670 | 2560 |
| ShiftGuard price check (A29) | 22927.0 | -0.01 | 0.005 | 309 |

## M2AD, twelve camera views (400 streams)

| Policy | Mean cost per stream | Recovered share of the oracle's saving | Harmful updates per stream | Labels per stream |
|---|---|---|---|---|
| Hindsight oracle | 18603.1 | 1 | 0.715 | 658 |
| Buy rule, misses priced (A34, frozen) | 24909.1 | 0.39 [0.35, 0.43] | 0.408 | 518 |
| Buy rule with priced stopping (A39) | 24878.3 | 0.39 | 0.382 | 405 |
| Same rule ignoring the prices (ablation) | 28528.2 | 0.04 | 1.032 | 807 |
| A32 rule (frozen) | 29560.2 | -0.06 | 1.138 | 688 |
| DISCERN gate | 28990.3 | -0.01 | 1.775 | 1283 |
| ease.ml/ci gate | 27741.9 | 0.12 | 1.628 | 1919 |
| Never update | 28943.7 | 0.00 | 0.000 | 0 |
| RAR | 27411.1 | 0.15 | 1.358 | 3062 |
| Plain statistical gate | 27997.5 | 0.09 | 1.025 | 3200 |
| ShiftGuard price check (A29) | 29016.7 | -0.01 | 0.032 | 1448 |

## Real-IAD, five cameras (400 streams)

| Policy | Mean cost per stream | Recovered share of the oracle's saving | Harmful updates per stream | Labels per stream |
|---|---|---|---|---|
| Hindsight oracle | 6736.5 | 1 | 0.298 | 244 |
| Buy rule, misses priced (A34, frozen) | 7869.7 | 0.67 [0.62, 0.73] | 0.238 | 366 |
| Buy rule with priced stopping (A39) | 8095.1 | 0.61 | 0.308 | 376 |
| Same rule ignoring the prices (ablation) | 10655.8 | -0.13 | 0.535 | 328 |
| A32 rule (frozen) | 10542.4 | -0.10 | 0.445 | 234 |
| DISCERN gate | 10562.2 | -0.11 | 0.610 | 407 |
| ease.ml/ci gate | 10211.7 | -0.00 | 0.592 | 862 |
| Never update | 10196.9 | 0.00 | 0.000 | 0 |
| RAR | 10786.0 | -0.17 | 0.625 | 942 |
| Plain statistical gate | 10974.7 | -0.23 | 0.540 | 960 |
| ShiftGuard price check (A29) | 10141.4 | 0.02 | 0.028 | 223 |

## Reading

With a missed defect priced at ten false alarms, the rule recovered 36% (M2AD lighting), 39% (M2AD views) and 67% (Real-IAD cameras) of the hindsight oracle's saving. Every promotion gate that judges accuracy (DISCERN, ease.ml/ci, RAR, the plain gate, the Amendment 32 rule) lost money against never updating on two of the three worlds, and so did the same rule with the prices ignored: the gain comes from bounding the saving at the declared prices, not from labelling disagreements. The rule also made fewer harmful updates (balanced accuracy down by more than a point) than any of these gates and than the oracle itself, which accepts some for their saving.

Limits: the periods are the datasets' own lighting and camera conditions taken in order, not time; the ten-to-one price is declared, not measured; the priced-stopping variant (Amendment 39) was not better than Amendment 34's rule here (its own predictions are in Amendment 40).