# Amendment 2 to the pre-registration (dated 16 December 2026)

This amendment was written and committed **before** any run on the seeds and the backbone it
names. The commit that adds this file, pushed to the public repository before any Amendment 2
job was started, is the record; its hash is listed in `docs/RESULTS.md`. The original
pre-registration ([`PREREGISTRATION.md`](PREREGISTRATION.md)) and Amendment 1
([`AMENDMENT_1.md`](AMENDMENT_1.md)) and all their results stay reported unchanged. Nothing below
is tuned on, or changed after seeing, any Amendment 2 result.

## 1. Why

Amendment 1 found, on fresh seeds 400–409, that ShiftGuard makes far fewer harmful updates than
retraining on every drift alarm, but that once verified labels are priced it costs more than
never retraining (+150 per seed, Holm p = 0.018). An **exploratory** breakdown of those committed
runs (`scripts/diagnostics.py`, `results/diagnostics/diagnostics.json`) traced almost all of the
extra cost to verified labels bought by rule R5 (INVESTIGATE): under a persistent shift R5 fires
on 79–90% of the batches after the change, and each firing extends the full-labelling window, so
ShiftGuard labels everything for the rest of the stream while rarely promoting a model (at most
0.7 promotions per run).

Two questions follow, and a reviewer would ask both:

1. Does a simple, declared limit on re-investigating the same drift episode remove that cost
   without giving back the safety result?
2. Do the results depend on DINOv2, or do they hold with a foundation model trained with a
   different objective?

The fix in (1) was designed **after** seeing the exploratory diagnosis on seeds 400–409. That is
exactly why it is tested here on seeds that have never been used.

## 2. What changes (code committed with this amendment)

| Change | Where |
|---|---|
| **New policy `sg_patience`**: ShiftGuard whose rule R5 does not re-open an investigation within `reinvestigate_after` = **8 batches** of the last one, unless the drift signal (input drift or high uncertainty) went quiet on some batch in between (a new drift episode). Skipped re-investigations are logged as rule R5p and counted (`patience_skips`). Everything else (R1–R4, R6, the gate, rollback, the length of one investigation window) is ShiftGuard unchanged. **8 batches is fixed in advance, not tuned**: it is the 200-item payback horizon already declared for `sg_budget` in Amendment 1 (`budget_rule.horizon_items`). | `simulate.run_policy`, `params.yaml: patience` |
| **Second foundation-model backbone**: OpenAI CLIP ViT-B/16 (contrastive image–text pre-training, via `open_clip`, weights `openai`), 512-d image embedding, frozen, extracted on GitHub's CPU runners for all nine image variants. Weight-file checksums and library versions are recorded per job. | `features.py`, `.github/workflows/amendment2.yml` |
| **CLIP thresholds**: the CLIP controller thresholds and the periodic interval K are chosen by the **unchanged** `tune` stage (same tuning seeds 100–102, tuning stream, scenarios, grid, edge rule and cost as Amendment 1), then frozen. DINOv2 keeps the frozen Amendment 1 thresholds. | `tune.py --backbone`, `results/tuning_clip/` |
| **Fresh seeds 600–609**: their splits go in a separate file (`splits_amendment2.csv`) so the pinned `splits.csv` stays byte-identical; the same leakage audit is run on them. | `data.py`, `simulate.build_world` |
| **One more exploratory ablation**, `sg_no_prevalence_rule` (rule R4 removed), so every rule of the table has an ablation. | `simulate.run_policy` |

**Development checks done before this amendment (honest history).** The new code has not been
run on any seed before this commit; it is checked only by the unit tests on synthetic features
(CI). Seeds 600–609 have never been used for anything.

## 3. Confirmatory tests

Common to all tests: the ten-scenario VisA suite of Amendment 1; per seed each metric is summed
over the suite; policies are compared per seed on identical streams; exact two-sided sign-flip
permutation test over the ten seeds; 95% percentile bootstrap interval of the mean paired
difference; a (corrected) p of 0.05 or more is reported as inconclusive whatever the mean. The
operational cost is the declared Amendment 1 cost, unchanged.

### 3.1 DINOv2-S/14, seeds 600–609

**Primary** (α = 0.05, one test): operational cost, `sg_patience` − `shiftguard`.

**Key secondaries** (one Holm family of six):

| # | Metric | Comparison | What it answers |
|---|---|---|---|
| D1 | operational cost | `sg_patience` − `static` | does the fix make updating worth it? |
| D2 | operational cost | `sg_patience` − `unc_review` | versus the cheapest Amendment 1 policy |
| D3 | operational cost | `sg_patience` − `sg_budget` | versus the Amendment 1 label-budget rule |
| D4 | harmful updates | `sg_patience` − `drift_only` | is the safety result kept against naive retraining? |
| D5 | harmful updates | `sg_patience` − `shiftguard` | does the fix give back safety? |
| D6 | decision errors | `sg_patience` − `static` | does it make fewer wrong decisions? |

**Declared reading of D5.** A non-significant difference is not evidence of no difference. Safety
is reported as **kept** only if the upper end of the 95% bootstrap interval of D5 is below
**+0.5 harmful updates per seed** (summed over the suite); otherwise it is reported as not shown.

**Replication** (reported as a single test, not part of a family): the Amendment 1 primary,
harmful updates `shiftguard` − `drift_only`, on seeds 600–609.

### 3.2 CLIP ViT-B/16, seeds 600–609

One Holm family of four:

| # | Metric | Comparison |
|---|---|---|
| C1 | harmful updates | `shiftguard` − `drift_only` |
| C2 | operational cost | `shiftguard` − `static` |
| C3 | operational cost | `sg_patience` − `shiftguard` |
| C4 | operational cost | `sg_patience` − `static` |

## 4. Exploratory (labelled as such wherever reported)

- Every ablation minus the full controller, per seed, on both backbones (no correction).
- Sensitivity to the label and review price (0, 0.05, 0.2), `sg_patience` against `shiftguard` and
  `static`.
- Per-scenario means.
- MVTec AD 2 real-lighting replay with `sg_patience` on seeds 500–509. These seeds were used in
  Amendment 1 for every other policy, so this is exploratory only.
- The Amendment 1 baselines matched to ShiftGuard's label count (`*_m`) are rerun unchanged;
  they stay matched to `shiftguard`, not to `sg_patience`.

## 5. What will be reported whatever comes out

All of the above, in `docs/RESULTS.md`, the README, the evaluator report and the paper drafts,
next to the v1 and Amendment 1 results. If `sg_patience` is not cheaper than `shiftguard`, or not
cheaper than `static`, or gives back safety, that is the result. If CLIP behaves differently from
DINOv2, that is reported as a limit of the claim. No threshold, seed, scenario, cost weight or
test is changed after the runs start.

## 6. Analysis code

`src/shiftguard/amendment2.py` (needs numpy and pandas only) computes everything in sections 3
and 4 from the merged runs and writes `results/amendment2/analysis.json`.
`scripts/merge_amendment2.py` merges the per-job outputs from the `amendment2-results` branch.
