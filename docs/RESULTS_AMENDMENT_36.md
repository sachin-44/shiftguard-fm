# Amendment 36 results: the frozen buy rule on many-class decisions

Generated from the fresh-seed runs declared in docs/AMENDMENT_36.md before they ran. Unit: the seed (mean over four conditions); Wilcoxon signed-rank, Holm over twelve.

**5 of 12 declared predictions held; the amendment is not supported.** No deployment had a negative true gain on the images it was judged on (0 of 72).

| Stream | Comparison | Predicted | Mean A - B per seed | Seeds A higher | Holm p | As predicted |
|---|---|---|---|---|---|---|
| CLEAR-10 (DINOv2) | buy rule vs Never update | at most 1% higher | 3.0 | 6 of 10 | 1.000 | no |
| CLEAR-10 (DINOv2) | buy rule vs Update every period | lower | -1225.6 | 0 of 10 | 0.023 | yes |
| CLEAR-10 (DINOv2) | buy rule vs DISCERN gate | lower | -29.0 | 2 of 10 | 0.059 | no |
| CLEAR-10 (DINOv2) | buy rule vs ease.ml/ci gate | lower | -116.4 | 0 of 10 | 0.023 | yes |
| WCS camera traps | buy rule vs Never update | lower | 1.2 | 4 of 10 | 1.000 | no |
| WCS camera traps | buy rule vs Update every period | lower | -381.2 | 0 of 10 | 0.023 | yes |
| WCS camera traps | buy rule vs DISCERN gate | lower | -2.7 | 4 of 10 | 1.000 | no |
| WCS camera traps | buy rule vs ease.ml/ci gate | lower | -184.2 | 0 of 10 | 0.023 | yes |
| Snapshot Serengeti | buy rule vs Never update | lower | -7.2 | 3 of 10 | 1.000 | no |
| Snapshot Serengeti | buy rule vs Update every period | lower | -198.4 | 0 of 10 | 0.023 | yes |
| Snapshot Serengeti | buy rule vs DISCERN gate | lower | 31.6 | 7 of 10 | 0.244 | no |
| Snapshot Serengeti | buy rule vs ease.ml/ci gate | lower | 81.2 | 10 of 10 | 0.023 | no |

## CLEAR-10 (DINOv2), every label at once (40 streams)

| Policy | Mean cost per stream | Recovered share | Harmful updates per stream | Labels per stream |
|---|---|---|---|---|
| Hindsight oracle | 680.6 | 1 | 0.000 | 175 |
| Buy rule (A34) | 718.8 | -0.09 | 0.000 | 208 |
| DISCERN gate | 747.8 | -0.91 | 0.150 | 700 |
| ease.ml/ci gate | 835.2 | -3.40 | 0.075 | 1578 |
| Never update | 715.8 | 0.00 | 0.000 | 0 |
| Update every period | 1944.3 | -34.99 | 2.000 | 1600 |
| Plain statistical gate | 958.4 | -6.91 | 0.000 | 2560 |

## WCS camera traps, every label at once (40 streams)

| Policy | Mean cost per stream | Recovered share | Harmful updates per stream | Labels per stream |
|---|---|---|---|---|
| Hindsight oracle | 2711.8 | 1 | 0.000 | 205 |
| Buy rule (A34) | 2830.3 | -0.01 | 0.025 | 786 |
| DISCERN gate | 2833.0 | -0.03 | 0.100 | 841 |
| ease.ml/ci gate | 3014.6 | -1.58 | 0.300 | 3575 |
| Never update | 2829.1 | 0.00 | 0.000 | 0 |
| Update every period | 3211.6 | -3.26 | 1.575 | 800 |
| Plain statistical gate | 2870.0 | -0.35 | 0.250 | 1280 |

## Snapshot Serengeti, every label at once (40 streams)

| Policy | Mean cost per stream | Recovered share | Harmful updates per stream | Labels per stream |
|---|---|---|---|---|
| Hindsight oracle | 2682.7 | 1 | 0.000 | 250 |
| Buy rule (A34) | 2807.6 | 0.06 | 0.000 | 760 |
| DISCERN gate | 2775.9 | 0.29 | 0.000 | 915 |
| ease.ml/ci gate | 2726.4 | 0.67 | 0.050 | 3217 |
| Never update | 2814.8 | 0.00 | 0.000 | 0 |
| Update every period | 3005.9 | -1.45 | 1.100 | 800 |
| Plain statistical gate | 2846.1 | -0.24 | 0.000 | 1280 |

## Reading

The guarantee held, but the rule, frozen at the label cap chosen on two-way practice streams (160), recovered almost none of the oracle's saving on many-class streams: it spent 760 to 790 labels per stream on the camera traps and Serengeti, mostly on probes that reached the cap without a decision, and deployed rarely. ease.ml/ci, which deploys on a point estimate minus a tolerance, recovered 67% on Snapshot Serengeti and was cheaper than the rule there (81.2 per stream). The many-class case needs a stopping rule that prices the next labels, not a fixed cap.