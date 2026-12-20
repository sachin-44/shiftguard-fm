# Amendment 13: the cost model refitted on ten practice seeds, tested at 216 batches

Declared on 20 Dec 2026, before any run on its test seeds (1600–1609). Every earlier result,
including Amendment 12's, is kept as reported. Free GitHub CPU runners only; no GPU hours and no new
data access.

## Why

Amendment 12's model, D(L) = a + b (L − 8), was supported on fresh seeds (15 of 16 predictions inside
their 95% intervals), but it was fitted on three tuning seeds, so most intervals were wide and the
test checked direction and size only. Its one miss, M2AD camera, came from a degenerate interval
[0, 0]: no tuning seed retrained there, while a fresh seed did once.

## What changes (declared before any run)

1. **Fitting seeds**: ten practice seeds, 110–119, never used before, used only to fit the model
   (the same two lengths, 24 and 72 batches, and the same policies `static_chow`, `static_free`,
   `sg_cost`). They are not tuning seeds for anything else.
2. **Interval floor**: a prediction interval is never narrower than one unneeded retrain per seed
   spread over the part's scenarios (retrain price 10 divided by the number of scenarios, per run),
   because a policy can retrain once by chance where no fitting seed did. This is the fix for the
   Amendment 12 miss, chosen from that miss and stated here before the test.
3. **Signed predictions**: a prediction is signed (positive or negative) only when its interval
   excludes zero; otherwise it predicts no clear difference.
4. **Test length**: 216 batches (the change at batch 8; 208 batches after it), three times the
   longest fitted length, on fresh seeds 1600–1609.

The model, the policies, the costs and everything else are unchanged.

## Predictions (fitted on seeds 110–119; `results/amendment13/predictions.json`, not changed after this commit)

Cost per run, `sg_cost` minus the named policy, mean of ten new seeds, at 216 batches. The width
column compares the interval for `sg_cost` − `static_chow` with Amendment 12's (at 144 batches).

| Part | b per batch vs `static_chow` | vs `static_chow` at 216 [95% interval] | Signed prediction | Interval width | Break-even length (batches) | vs `static_free` at 216 [95% interval] |
|---|---|---|---|---|---|---|
| VisA, DINOv2 | -0.122 | -23.5 [-44.7, -2.2] | negative | 42.5 (was 57.4) | 24.4 | +245.9 [+224.7, +267.2] |
| VisA, CLIP | -0.207 | -40.3 [-70.9, -9.7] | negative | 61.1 (was 524.9) | 21.8 | +229.1 [+198.3, +259.9] |
| VisA, SigLIP | -0.570 | -112.9 [-180.6, -45.2] | negative | 135.4 (was 146.6) | 18.0 | +156.5 [+88.6, +224.5] |
| KSDD2, DINOv2 | -0.196 | -38.4 [-92.7, +15.9] | none (interval holds 0) | 108.6 (was 53.0) | 20.4 | +231.6 [+176.7, +286.4] |
| MVTec AD 2 | -0.066 | -8.3 [-37.5, +20.9] | none (interval holds 0) | 58.4 (was 62.0) | 90.8 | +262.4 [+231.8, +293.0] |
| Real-IAD | -0.002 | -0.3 [-2.0, +1.3] | none (interval holds 0) | 3.3 (was 8.0) | 6.5 | +270.3 [+268.0, +272.6] |
| M2AD camera | -0.001 | -0.1 [-1.7, +1.6] | none (interval holds 0) | 3.3 (was 0.0) | 166.4 | +269.9 [+268.1, +271.7] |
| M2AD lighting | +0.017 | +3.7 [+0.0, +7.3] | positive | 7.2 (was 13.6) | never | +273.7 [+269.9, +277.4] |

Every prediction against `static_free` is positive: the model again says retraining that buys labels
never beats the rule without them. Against `static_chow`, it now predicts a clear saving on VisA with
all three backbones, no clear difference on KSDD2, MVTec AD 2, Real-IAD and M2AD camera, and a small
extra cost on M2AD lighting.

## Runs

80 jobs (eight parts × seeds 1600–1609) at 216 batches on free GitHub runners
(`.github/workflows/amendment13.yml`), merged with `scripts/merge_amendment13.py`, analysed with
`python -m shiftguard.amendment13`.

## Declared tests

- **Family M (confirmatory)**: operational cost, `sg_cost` − `static_chow`, every scenario, at 216
  batches, on each of the eight parts; Wilcoxon signed-rank on per-seed totals, two-sided, Holm within
  the family (8 tests).
- **Prediction checks (declared criteria, as in Amendment 12)**: the model is declared **supported** if
  at least 13 of the 16 observed means fall inside their 95% intervals and no signed prediction has
  the wrong sign; otherwise **not supported**. Interval widths are reported against Amendment 12's.

Whatever the outcome, it is reported in the paper.
