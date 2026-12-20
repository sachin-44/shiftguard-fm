# Amendment 14: the cost model with a learning-curve term

Declared on 20 Dec 2026, before any run on its test seeds (1700–1709). Every earlier result,
including Amendments 12 and 13, is kept as reported. Free GitHub CPU runners only; no GPU hours and no
new data access.

## Why

Amendment 13's model, D(L) = a + b (L − 8), fitted at 24 and 72 batches on practice seeds 110–119,
met its declared criterion at 216 batches, but both of its misses were on VisA with CLIP, where
retraining saved more than predicted (observed −103.1 per run against −40.3 predicted). A straight
line fitted early assumes the saving per batch stops growing after 72 batches; if retrained models keep
improving as more reviewed and verified images arrive, it does not.

## Diagnosis, on practice seeds only

The ten practice seeds 110–119 were also run at 144 batches (80 jobs, `results/amendment14/design/`).
On every part the saving per batch of `sg_cost` over `static_chow` measured between 72 and 144 batches
(late slope) is larger than between 24 and 72 (early slope); see the table. The saving keeps growing,
so the linear model fitted early under-predicts longer deployments.

## The model (frozen from here)

**Learning-curve model (primary)**: the saving per batch is taken from the latest fitted segment,
and the prediction is extrapolated from the longest fitted length:
D(L) = D(144) + b_late (L − 144), with b_late = (D(144) − D(72)) / 72, per practice seed, then
averaged. It equals the linear model when the saving per batch has stopped changing, and it uses only
practice-seed runs. **Linear model (comparison)**: Amendment 13's model, refitted on the same seeds at
24 and 72 batches. Prediction intervals, the floor of one chance retrain, and signed predictions are
as declared in Amendment 13.

## Predictions at 216 batches (fitted on seeds 110–119; `results/amendment14/predictions.json`, not changed after this commit)

Cost per run, mean of ten new seeds.

| Part | Early slope | Late slope | Learning-curve: sg_cost − static_chow [95% interval] | Signed | Linear: sg_cost − static_chow [95% interval] | Learning-curve: sg_cost − static_free [95% interval] |
|---|---|---|---|---|---|---|
| VisA, DINOv2 | -0.122 | -0.190 | -33.2 [-55.0, -11.4] | negative | -23.5 [-44.7, -2.2] | +236.3 [+215.0, +257.6] |
| VisA, CLIP | -0.207 | -0.292 | -52.4 [-90.6, -14.3] | negative | -40.3 [-70.9, -9.7] | +217.1 [+179.1, +255.2] |
| VisA, SigLIP | -0.570 | -0.681 | -128.9 [-198.4, -59.5] | negative | -112.9 [-180.6, -45.2] | +140.6 [+70.8, +210.4] |
| KSDD2, DINOv2 | -0.196 | -0.254 | -46.6 [-97.7, +4.4] | none | -38.4 [-92.7, +15.9] | +222.9 [+172.0, +273.8] |
| MVTec AD 2 | -0.066 | -0.215 | -29.7 [-53.9, -5.6] | negative | -8.3 [-37.5, +20.9] | +240.2 [+216.5, +263.8] |
| Real-IAD | -0.002 | -0.008 | -1.3 [-3.1, +0.5] | none | -0.3 [-2.0, +1.3] | +269.2 [+266.2, +272.2] |
| M2AD camera | -0.001 | -0.007 | -1.0 [-4.8, +2.8] | none | -0.1 [-1.7, +1.6] | +268.9 [+264.4, +273.4] |
| M2AD lighting | +0.017 | +0.009 | +2.5 [+0.1, +4.9] | positive | +3.7 [+0.0, +7.3] | +272.2 [+269.9, +274.5] |

## Runs

80 jobs (eight parts × fresh seeds 1700–1709, never used before) at 216 batches on free GitHub runners
(`.github/workflows/amendment14.yml`), merged with `scripts/merge_amendment14.py`, analysed with
`python -m shiftguard.amendment14`.

## Declared tests

- **Family N (confirmatory)**: operational cost, `sg_cost` − `static_chow`, every scenario, at 216
  batches, eight parts, Wilcoxon signed-rank on per-seed totals, two-sided, Holm (8 tests).
- **Prediction checks (declared criteria, as in Amendments 12 and 13)**, for the learning-curve model:
  **supported** if at least 13 of the 16 observed means fall inside their 95% intervals and no signed
  prediction has the wrong sign; otherwise **not supported**. The same criterion is reported for the
  linear model.
- **Declared comparison**: for `sg_cost` − `static_chow`, the absolute error of each model on each of
  the eight parts and their mean; the fix is declared to **help** if the learning-curve model has the
  smaller mean absolute error and its VisA CLIP prediction is inside its interval.

Whatever the outcome, it is reported in the paper.
