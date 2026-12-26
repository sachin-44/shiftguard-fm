# Amendment 34 results: the priced buy rule with a stream-level guarantee

Generated from the fresh-seed runs declared in docs/AMENDMENT_34.md (part 2) before they ran. Unit: the seed (mean over seven labels and four conditions); Wilcoxon signed-rank, Holm over twelve.

**9 of 12 declared predictions held; the amendment is not supported.** Both point predictions held: recovered share at least 0.25 on every stream, and no stream had a deployment whose true gain on the images it was judged on was below zero (Theorem 1's event; 0 of 372 deployments).

| Stream | Comparison | Predicted | Mean A - B per seed | Seeds A higher | Holm p | As predicted |
|---|---|---|---|---|---|---|
| CLEAR-10 (DINOv2) | buy rule vs Never update | at most 1% higher | -17.7 | 4 of 10 | 0.097 | no |
| CLEAR-10 (DINOv2) | buy rule vs DISCERN gate | lower | -50.2 | 0 of 10 | 0.023 | yes |
| CLEAR-10 (DINOv2) | buy rule vs ease.ml/ci gate | lower | -57.1 | 0 of 10 | 0.023 | yes |
| CLEAR-10 (DINOv2) | buy rule vs RAR | lower | -32.7 | 0 of 10 | 0.023 | yes |
| WCS camera traps | buy rule vs Never update | lower | -68.2 | 2 of 10 | 0.039 | yes |
| WCS camera traps | buy rule vs DISCERN gate | lower | 0.4 | 7 of 10 | 0.645 | no |
| WCS camera traps | buy rule vs ease.ml/ci gate | lower | -109.3 | 1 of 10 | 0.023 | yes |
| WCS camera traps | buy rule vs RAR | lower | -111.6 | 0 of 10 | 0.023 | yes |
| Snapshot Serengeti | buy rule vs Never update | lower | -94.2 | 0 of 10 | 0.023 | yes |
| Snapshot Serengeti | buy rule vs DISCERN gate | lower | -9.6 | 4 of 10 | 0.645 | no |
| Snapshot Serengeti | buy rule vs ease.ml/ci gate | lower | -100.9 | 0 of 10 | 0.023 | yes |
| Snapshot Serengeti | buy rule vs RAR | lower | -127.5 | 0 of 10 | 0.023 | yes |

## CLEAR-10 (DINOv2) (280 streams)

| Policy | Mean cost per stream | Recovered share of the oracle's saving | Harmful updates per stream | Streams with any harmful update | Labels per stream |
|---|---|---|---|---|---|
| Hindsight oracle | 243.3 | 1 | 0.039 | 0.04 | 109 |
| Buy rule (A34) | 270.2 | 0.40 [0.06, 0.61] | 0.064 | 0.06 | 158 |
| A32 rule (frozen) | 273.1 | 0.33 | 0.025 | 0.02 | 113 |
| DISCERN gate | 320.3 | -0.73 | 0.571 | 0.39 | 611 |
| ease.ml/ci gate | 327.3 | -0.88 | 0.107 | 0.10 | 953 |
| Never update | 287.9 | 0.00 | 0.000 | 0.00 | 0 |
| RAR | 302.9 | -0.34 | 0.004 | 0.00 | 143 |
| Plain statistical gate | 528.5 | -5.39 | 0.014 | 0.01 | 2560 |
| ShiftGuard price check (A29) | 288.4 | -0.01 | 0.000 | 0.00 | 11 |

Deployments by the rule: 83; with negative true gain on the judged images: 0. The lower bound lay at or below the true gain in 100.0% of looks.
By condition (never update / oracle / rule / A32): full/clean: 263.4 / 211.4 / 258.7 / 252.8; full/noisy: 267.1 / 261.7 / 263.9 / 273.6; small/clean: 343.3 / 222.1 / 265.0 / 281.0; small/noisy: 278.0 / 278.0 / 293.1 / 284.9.

## WCS camera traps (280 streams)

| Policy | Mean cost per stream | Recovered share of the oracle's saving | Harmful updates per stream | Streams with any harmful update | Labels per stream |
|---|---|---|---|---|---|
| Hindsight oracle | 699.6 | 1 | 0.182 | 0.17 | 119 |
| Buy rule (A34) | 760.5 | 0.53 [0.33, 0.68] | 0.157 | 0.14 | 197 |
| A32 rule (frozen) | 764.0 | 0.50 | 0.146 | 0.14 | 155 |
| DISCERN gate | 760.1 | 0.53 | 0.354 | 0.28 | 446 |
| ease.ml/ci gate | 869.8 | -0.32 | 0.304 | 0.28 | 1889 |
| Never update | 828.7 | 0.00 | 0.000 | 0.00 | 0 |
| RAR | 872.1 | -0.34 | 0.089 | 0.09 | 1102 |
| Plain statistical gate | 856.8 | -0.22 | 0.114 | 0.11 | 1280 |
| ShiftGuard price check (A29) | 845.8 | -0.13 | 0.075 | 0.07 | 299 |

Deployments by the rule: 131; with negative true gain on the judged images: 0. The lower bound lay at or below the true gain in 99.8% of looks.
By condition (never update / oracle / rule / A32): full/clean: 710.0 / 587.2 / 671.9 / 674.3; full/noisy: 707.9 / 703.8 / 716.6 / 715.0; small/clean: 1029.1 / 715.5 / 823.8 / 834.6; small/noisy: 867.7 / 792.0 / 829.7 / 832.1.

## Snapshot Serengeti (280 streams)

| Policy | Mean cost per stream | Recovered share of the oracle's saving | Harmful updates per stream | Streams with any harmful update | Labels per stream |
|---|---|---|---|---|---|
| Hindsight oracle | 895.5 | 1 | 0.207 | 0.18 | 146 |
| Buy rule (A34) | 927.4 | 0.75 [0.63, 0.90] | 0.143 | 0.13 | 216 |
| A32 rule (frozen) | 940.3 | 0.65 | 0.139 | 0.14 | 154 |
| DISCERN gate | 937.0 | 0.67 | 0.357 | 0.29 | 466 |
| ease.ml/ci gate | 1028.4 | -0.05 | 0.346 | 0.33 | 1889 |
| Never update | 1021.6 | 0.00 | 0.000 | 0.00 | 0 |
| RAR | 1054.9 | -0.26 | 0.057 | 0.05 | 1051 |
| Plain statistical gate | 1052.9 | -0.25 | 0.089 | 0.09 | 1280 |
| ShiftGuard price check (A29) | 1034.7 | -0.10 | 0.011 | 0.01 | 203 |

Deployments by the rule: 161; with negative true gain on the judged images: 0. The lower bound lay at or below the true gain in 99.8% of looks.
By condition (never update / oracle / rule / A32): full/clean: 946.4 / 785.0 / 829.1 / 838.5; full/noisy: 919.8 / 919.8 / 930.5 / 926.0; small/clean: 1172.8 / 852.4 / 934.2 / 962.7; small/noisy: 1047.6 / 1024.9 / 1016.0 / 1034.1.

## What failed

- CLEAR-10, non-inferiority to never updating: the rule cost 17.7 less per stream on average, but 4 of 10 seeds cost more, and the one-sided test (raw p 0.032) did not survive Holm (0.097).
- Against DISCERN on the camera traps (+0.4 per stream) and on Snapshot Serengeti (-9.6) the costs were not distinguishable. DISCERN, used as a promotion gate on a candidate refitted every period, recovered about the same share of the oracle's saving there (0.53 and 0.67 against 0.53 and 0.75), with 2.2 to 2.3 times the labels and 2.3 to 2.5 times the harmful updates per stream. On CLEAR-10, where updating rarely pays, DISCERN cost 50.2 more per stream than the rule.

## Do reruns now give identical numbers?

No. A repeat of 63 of the 210 test jobs on the same seeds (GitHub assigned the machines) gave equal
per-period costs in 95.5% (CLEAR-10), 76.6% (camera traps) and 87.2% (Snapshot Serengeti) of rows.
Switching off NumPy's AVX-512 code paths, on top of one pinned OpenBLAS routine set and one thread, did
not remove the differences. They come almost entirely from the machine type: where the run and its
repeat landed on different processors, 17.5% of a stream's rows differed on average; on the same
processor type, 1.9% (16 pairs; 14 of them identical). The decision procedures are exact; the logistic
fits underneath them are not bit-identical across processors, and a tiny change in a fitted model can
change a later decision. Conclusions are drawn on the seed level, where the repeat agrees with the run
(`results/amendment34/runs_b`).
