# Amendment 28: Amendment 27 repeated with a second backbone (CLIP) on CLEAR-10

Declared on 23 Dec 2026 (IST), before any run on its test seeds (3000–3009). Every earlier result is kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access (CLEAR-10 as in
Amendments 26 and 27, now embedded with frozen CLIP ViT-B/16 as well; only features are kept).

## Why

Amendment 27 showed, with DINOv2 features, that buying labels only when the drift test fires beats
scheduled retraining on CLEAR-10. A reviewer can ask whether that depends on one backbone. This round
repeats the same design and the same four tests with CLIP ViT-B/16, the second backbone used throughout
the paper, with nothing retuned.

## Design (frozen from here; `src/shiftguard/clearstream28.py`)

Exactly Amendment 27's design, policies, frozen drift test (alpha 0.01, 100 images) and frozen gate,
with CLIP ViT-B/16 features (224 px, bicubic) in place of DINOv2. Practice classes baseball, bus and
camera with seeds 100–102 (`results/amendment28/design.json`): the drift test fired in 18% to 29% of
periods, more often than with DINOv2. Per stream of nine periods, cost (harmful updates):

| Practice | No update | Update every period | Gate every period | Drift fires, no gate | ShiftGuard |
|---|---|---|---|---|---|
| full/clean | 48.5 (0) | 221.6 (0.44) | 317.6 (0.44) | 96.5 (0) | 124.5 (0) |
| full/noisy | 44.3 (0) | 830.8 (2.44) | 300.3 (0) | 476.0 (1.00) | 97.6 (0) |
| small/clean | 91.2 (0) | 250.6 (0.22) | 343.8 (0.11) | 135.6 (0) | 163.6 (0) |
| small/noisy | 126.8 (0) | 1493.5 (3.67) | 382.8 (0) | 845.4 (1.00) | 173.0 (0) |

The test uses the seven other classes and **fresh seeds 3000–3009**.

## Declared predictions

Family ZB, the same four tests as Amendment 27 (unit: the seed, 10 seeds, each the mean over the seven
classes and the conditions named; Wilcoxon signed-rank, two-sided, Holm over 4):

1. all four conditions, cost per stream: ShiftGuard − update every period **lower**;
2. all four conditions, cost per stream: ShiftGuard − gate every period **lower**;
3. all four conditions, harmful updates: ShiftGuard − update every period **lower**;
4. the two wrong-label conditions, harmful updates: ShiftGuard − update when drift fires without a gate
   **lower**.

**Supported** if all four come out as predicted with Holm p < 0.05.

## What would count against us, disclosed now

- **Not updating is expected to stay cheapest, by more than with DINOv2:** on practice classes
  ShiftGuard cost 1.4 to 2.6 times as much as not updating, because the drift test fires more often on
  CLIP features and the labels it then buys are not repaid.
- The drift test was frozen on DINOv2 features (Amendment 6); its firing rate on CLIP is not tuned and
  may be poorly matched to how much CLIP's accuracy actually changes.
