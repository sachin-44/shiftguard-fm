# Amendment 15: predicting, per deployment, whether labels and retraining will pay

Declared on 20 Dec 2026, before any run on its test seeds (1800–1809). Every earlier result,
including Amendments 12 to 14, is kept as reported. Free GitHub CPU runners only; no GPU hours and no
new data access.

## Why

Amendments 12 to 14 predicted the **mean** cost difference over ten seeds. Amendment 14's declared test
of its fix failed: on VisA with CLIP the saving at 216 batches was −145.9 per run against −52.4
predicted. Looking at the fresh-seed runs after that result, the miss came from a few seeds (for example
−358.7 and −301.4 per run) where the never-retrain model was hit hard by the JPEG and heavy-blur changes.
A population mean cannot see such a deployment coming. A deployment can, from its own first batches:
the verified labels that `sg_cost` buys also score the old champion, so the early cost difference is
observable in practice.

## The model (frozen from here)

For one deployment, with early length E = 24 and the change at batch 8:

- r = D(24) / 16, the cost difference `sg_cost` − `static_chow` per batch since the change, observed in
  the deployment's own first 24 batches (cost per run: seed total over the number of scenarios);
- predicted late slope s = alpha + beta · r, fitted per part by least squares;
- prediction D(L) = D(24) + s (L − 24), with a 95% prediction interval from the regression
  (t with n − 2 degrees of freedom, including the uncertainty of alpha and beta), never narrower than
  one chance retrain spread over the scenarios (as in Amendments 13 and 14); the mean over the ten test
  deployments gets the matching interval for a mean.

Every policy is causal, so a run of 24 batches is exactly the first 24 batches of a longer run with the
same seed (the stream is pre-drawn batch by batch and no cost depends on the run length).

## Design, on seeds already used only

Forty seeds per part that earlier amendments had already used (110–119 and 1500–1509 at 144 batches,
1600–1609 and 1700–1709 at 216) were re-run for their first 24 batches (48 jobs,
`results/amendment15/design/`). Three forms were compared by leave-one-group-out cross-validation
(four groups of ten seeds; errors in units of each part's SD): **persistence** (s = r) 1.44,
**population** (s = the pooled late slope, the Amendment 14 idea per deployment) 0.66, **regression**
0.55, with per-seed 95% coverage 0.96, 0.95 and 0.95. The regression form was chosen and refitted on all
forty seeds (`results/amendment15/model.json`, not changed after this commit):

| Part | Used seeds | alpha (per batch) | beta | Residual SD of the late slope | Population late slope (comparison) |
|---|---|---|---|---|---|
| VisA, DINOv2 | 40 | -0.192 | +0.392 | 0.104 | -0.195 (SD 0.109) |
| VisA, CLIP | 40 | -0.334 | +1.897 | 0.235 | -0.541 (SD 0.409) |
| VisA, SigLIP | 40 | -0.299 | +1.448 | 0.177 | -0.595 (SD 0.408) |
| KSDD2, DINOv2 | 40 | -0.225 | +0.906 | 0.134 | -0.214 (SD 0.229) |
| MVTec AD 2 | 40 | -0.094 | -0.107 | 0.120 | -0.124 (SD 0.122) |
| Real-IAD | 40 | -0.004 | +0.479 | 0.011 | -0.002 (SD 0.015) |
| M2AD camera | 40 | +0.001 | -0.002 | 0.012 | +0.001 (SD 0.012) |
| M2AD lighting | 40 | +0.009 | -0.049 | 0.009 | +0.008 (SD 0.009) |

## Runs

Fresh seeds 1800–1809, never used before, on all eight parts: 24 batches (the early part) and 288
batches (the test length, a third longer than any fitted run). Free GitHub runners
(`.github/workflows/amendment15.yml`), merged with `scripts/merge_amendment15.py`, analysed with
`python -m shiftguard.amendment15`.

## Declared tests

- **Family O (confirmatory)**: operational cost, `sg_cost` − `static_chow`, every scenario, at 288
  batches, eight parts, Wilcoxon signed-rank on per-seed totals, two-sided, Holm (8 tests).
- **C1, part means**: at least 7 of the 8 observed means inside their 95% intervals, and no signed
  mean prediction (interval excluding 0) with the wrong sign.
- **C2, per deployment**: at least 80% of the 80 deployments (8 parts × 10 seeds) inside their own 95%
  prediction interval.
- **C3, ranking**: on the five parts where retraining has paid before (VisA with DINOv2, CLIP and
  SigLIP, KSDD2, MVTec AD 2), Spearman correlation between predicted and observed per-seed differences
  of at least 0.5 on at least 4 of them.
- **Supported** if C1, C2 and C3 all hold; otherwise **not supported**, reported as such.
- Descriptive only: how many deployments get the sign right where the observed difference is larger
  than the floor; whether VisA with CLIP falls inside its interval.

## What would count against us

Any criterion failing is reported as a failure. A pass would mean the decision "keep paying for labels
and retraining, or stop" can be made per deployment after 24 batches; it would not show that the
simulated streams match a real line.
