# Amendment 12: a model of when labels and retraining pay, tested on a longer deployment

Declared on 20 Dec 2026, before any run on its seeds (1500–1509). Every earlier result is kept as
reported. Free GitHub CPU runners only; no GPU hours and no new data access.

## Why

Amendments 9–11 answered "does retraining save cost beyond the review rule?" one setting at a time:
not over 24-batch streams (Amendment 9), yes on VisA and KSDD2 over 72-batch streams (Amendment 10),
and never against the rule that buys no labels (Amendments 10–11). A reader needs the rule behind
these answers, stated in advance and tested where it has not been fitted.

## The model

For two policies, the difference in cost per run is modelled as linear in the number of batches
after the change: D(L) = a + b (L − 8), where L is the stream length in batches and the change
comes at batch 8. The intercept a holds one-off costs (unneeded retrains, the batches before a new
model is promoted); the slope b is the saving (negative) or extra cost (positive) per batch once
both policies have settled. Two consequences follow directly:

- Retraining beats the rule with labels once L exceeds the break-even length 8 − a/b, if b < 0.
- Against the rule without labels, the slope is b + λ r B, where λ r B = 0.1 × 0.5 × 25 = 1.25 is the
  price of the labels bought per batch. Retraining that buys labels at rate r can only ever beat the
  label-free rule if it saves more than 1.25 per batch, whatever the deployment length.

## Fitted on the tuning seeds only (100–102, at 24 and 72 batches; `results/amendment12/design/`)

a and b are fitted per tuning seed from the two lengths and averaged. Policies: `static_chow` (the
rule with labels), `static_free` (the rule without labels), `sg_cost` (Amendment 10's controller).
Predictions are per-run differences at L = 144 batches, with a 95% prediction interval for the mean
of ten new seeds (t interval from the spread over the three tuning seeds).

| Part | b: sg_cost − static_chow per batch | Predicted at 144 [95% interval] | Break-even length (batches) | b: sg_cost − static_free per batch | Predicted at 144 [95% interval] |
|---|---|---|---|---|---|
| VisA, DINOv2 | -0.083 | -9.9 [-38.6, +18.8] | 24.4 | +1.174 | +170.9 [+141.3, +200.6] |
| VisA, CLIP | -0.541 | -67.7 [-330.1, +194.8] | 19.0 | +0.716 | +113.2 [-148.9, +375.3] |
| VisA, SigLIP | -0.256 | -28.9 [-102.2, +44.4] | 31.2 | +1.001 | +151.9 [+76.0, +227.9] |
| KSDD2, DINOv2 | -0.097 | -10.9 [-37.4, +15.6] | 31.6 | +1.151 | +169.0 [+142.8, +195.2] |
| MVTec AD 2 | -0.061 | -4.6 [-35.6, +26.4] | 68.2 | +1.187 | +174.7 [+145.7, +203.7] |
| Real-IAD | -0.003 | -0.4 [-4.4, +3.6] | 24.0 | +1.251 | +180.2 [+174.0, +186.4] |
| M2AD camera | +0.000 | +0.0 [+0.0, +0.0] | never | +1.246 | +179.8 [+171.6, +187.9] |
| M2AD lighting | +0.012 | +1.4 [-5.4, +8.2] | never | +1.262 | +181.2 [+169.9, +192.4] |

What the fit says before any test:

- On every part the saving per batch of `sg_cost` over the rule with labels is at most 0.54
  (VisA, CLIP), well below the 1.25 per batch its labels cost. The model therefore predicts that
  `sg_cost` never beats the rule without labels, at any deployment length, on any part.
- Against the rule with labels, the model predicts a saving that grows with length on VisA and
  KSDD2 (break-even about 19 to 32 batches), little or none on MVTec AD 2, Real-IAD and M2AD.

## Runs

Fresh seeds 1500–1509, never used before, the same eight parts, streams of 144 batches (the change
at batch 8; 136 batches after it), policies `static_chow`, `static_free`, `sg_cost`. 80 jobs on
free GitHub runners (`.github/workflows/amendment12.yml`), merged with
`scripts/merge_amendment12.py`, analysed with `python -m shiftguard.amendment12`. The predictions
file `results/amendment12/predictions.json` is committed with this declaration and not changed
afterwards.

## Declared tests

- **Family L (confirmatory)**: operational cost, `sg_cost` − `static_chow`, every scenario, at 144
  batches, on each of the eight parts; Wilcoxon signed-rank on per-seed totals, two-sided, Holm
  within the family (8 tests).
- **Prediction checks (declared criteria)**: for each part and each of the two pairs (16
  predictions), whether the observed fresh-seed mean falls inside its 95% prediction interval and
  whether its sign matches the predicted sign. The model is declared **supported** if at least 13 of
  the 16 observed means fall inside their intervals and no prediction whose interval excludes zero
  has the wrong sign; otherwise it is declared **not supported**. A degenerate interval [0, 0]
  (M2AD camera, where no tuning seed retrained) predicts a difference of exactly zero.

Whatever the outcome, it is reported in the paper.
