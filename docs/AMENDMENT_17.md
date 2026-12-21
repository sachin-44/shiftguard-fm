# Amendment 17: a fair chance for fine-tuning

Declared on 21 Dec 2026, before any run on its test seeds (1905–1909). Amendment 16's results are kept
as reported. Free GitHub CPU runners only; no GPU hours and no new data access.

## Why

In Amendment 16 the LoRA and full fine-tuning recipes were standard defaults, not tuned. LoRA's
low-rank matrix was initialised with a larger spread than the PEFT library uses, and LoRA failed to
learn (balanced accuracy 0.5) on several units. A comparison against an under-trained baseline proves
little, so the recipes are re-chosen here on practice seeds and tested again on new ones.

## Design, on practice seeds 100 and 101 only

Four recipes (`params.yaml`, `amendment17.grid`), all with the PEFT library's default LoRA initialisation
(kaiming-uniform A, zero B), were run on practice seeds 100 and 101 under both shifts (16 jobs,
`results/amendment17/design.json`). Mean balanced accuracy on the shifted split:

| Recipe | LoRA lr | Full lr | Epochs | LoRA | Full fine-tuning |
|---|---|---|---|---|---|
| g1 | 1e-4 | 1e-5 | 3 | 0.715 | 0.716 |
| g2 | 3e-4 | 3e-5 | 3 | 0.758 | 0.604 |
| g3 | 1e-3 | 3e-6 | 3 | 0.708 | **0.720** |
| g4 | 3e-4 | 1e-5 | 6 | **0.792** | 0.718 |

The frozen-head refit reached 0.782 on the same practice units. The declared choice rule (highest
mean, separately for each method) picks **g4 for LoRA** and **g3 for full fine-tuning**. On the
practice seeds tuned LoRA is slightly ahead of the refit, so the test below can go against us.

## Test (frozen from here)

Fresh seeds 1905–1909, never used before, both shifts (10 units), same data, labelled budget (200
shifted images) and metrics as Amendment 16; methods: static, refit, LoRA (g4), full fine-tuning (g3).

- **Family Q (confirmatory)**: shifted-split BA, LoRA − refit and full − refit, paired over the 10
  units, Wilcoxon signed-rank, two-sided, Holm (2 tests).
- **Declared rule (Amendment 16's, unchanged)**: the refit "is enough" only if the upper end of the 95%
  bootstrap interval of the mean BA gain over the refit is at most 0.02 for both LoRA and full
  fine-tuning. If tuned LoRA beats the refit by more, we report that ShiftGuard trades that accuracy for
  several hundred times less compute and a registry artifact about 30 times smaller, and we state when
  the trade is worth it.
