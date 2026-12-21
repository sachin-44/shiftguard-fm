# Amendment 16: how should the model adapt once a shift is confirmed?

Declared on 21 Dec 2026, before any run on its test seeds (1900–1904). Every earlier result is kept as
reported. Free GitHub CPU runners only; no GPU hours and no new data access.

## Why

ShiftGuard adapts by refitting a small head on **frozen** foundation-model features. A
foundation-model reviewer will ask whether parameter-efficient or full fine-tuning, or prompting with
no training at all, would adapt better, and at what compute and inference cost. Until now that choice
was assumed.

## Design (frozen from here)

For each test seed (VisA, six categories, seeded leakage-audited split) and each of the two
pre-registered shifts that hurt the frozen head most (heavy blur, JPEG quality 10):

- **Data, identical for every method.** Clean training split (40% of images); an adaptation set of
  n = 200 labelled images drawn from the stream split under the shift, stratified by label (one draw
  per seed); evaluation on the held-out test split, clean and shifted.
- **Methods.**
  - `static`: frozen DINOv2-S/14 features ([CLS; mean patch], 768-d), standardised, class-balanced
    logistic regression on the clean training images only;
  - `refit`: the same head refitted on clean training + adaptation images (ShiftGuard's action);
  - `lora`: DINOv2-S/14 with rank-8 LoRA (alpha 16) on every attention qkv projection plus a linear
    head, trained on the same images (AdamW, LoRA lr 1e-3, head lr 1e-3, weight decay 0.01, batch 32,
    3 epochs, class-weighted cross-entropy, no augmentation);
  - `full`: every DINOv2-S/14 weight plus a linear head, same recipe with backbone lr 1e-5;
  - `zeroshot`: CLIP ViT-B/16 (OpenAI weights) with three normal and three anomalous text prompts per
    category, no training and no labels.
  These hyperparameters are standard defaults (`params.yaml`, `amendment16`) and were **not tuned**.
- **Metrics.** Balanced accuracy (BA) at threshold 0.5 and AUROC, clean and shifted; trainable
  parameters; training CPU seconds and wall seconds; inference milliseconds per image; what a new
  version adds to the model registry (MB). Every method of a unit runs on the same runner.

A code check ran once on tuning seed 100 (heavy blur) with 120 training images, 40 adaptation images and
one epoch (`amendment16-results` branch, `100_heavy_blur_smoke`); it checks that the code runs and is not
used for any decision.

## Declared tests

- **Family P (confirmatory)**: BA on the shifted test split, paired over the 10 seed-shift units,
  Wilcoxon signed-rank, two-sided, Holm (4 tests): refit − static, LoRA − refit, full − refit,
  zero-shot − static.
- **Declared rule**: we will say the frozen-head refit "is enough" only if the upper end of the 95%
  bootstrap interval of the mean BA gain over the refit is at most 0.02 for **both** LoRA and full
  fine-tuning. Otherwise we report the gain of fine-tuning and its compute cost, and ShiftGuard's choice
  of the refit becomes a stated trade-off, not a free one.
- Reported, not tested: clean-split BA (forgetting), AUROC, compute ratios against the refit.

## What would count against us

Fine-tuning beating the refit by more than 0.02 BA on the shifted split would mean ShiftGuard leaves
accuracy on the table to save compute. Zero-shot prompting matching the static head would mean the
labelled head adds little. Both outcomes will be reported as they come.
