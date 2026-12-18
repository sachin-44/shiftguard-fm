# Amendment 6 to the pre-registration (dated 18 December 2026, IST)

Written and committed **before** any run of the new drift test on a confirmatory seed or on any
dataset other than the VisA tuning seeds. The commit that adds this file is the record. Every
earlier result, Amendment 5 included, stays reported unchanged.

## 1. Why, and what was seen before this was written

Amendment 5 found that on Real-IAD the camera change lowered the never-updated model's balanced
accuracy from 0.749 to 0.694, yet the drift rule (Evidently's default K-S rule on the top 20 PCA
components) flagged only 1.5% of post-change batches, so the controller never acted and its safety
claim was not tested. A likely reason: with 30 products in the reference set, the top components
mostly separate products, and a change that moves every image a little away from its own product
barely shows in them. The author asked for a drift test that catches such changes.

This amendment is therefore **designed after seeing Amendment 5's result**, exactly as
`sg_review` was designed after Amendment 2. It is tested only on seeds never used before.

## 2. The new drift test (fixed here, not tuned on any test data)

`NNDriftMonitor` in `src/shiftguard/drift.py`:

- For each monitored image, the cosine distance from its frozen embedding to the nearest
  embedding among the champion's training images (k = 1).
- Window statistic: the **median** of those distances over the same window as the K-S rule (the
  last 4 batches, up to 100 images).
- Null distribution: the same median for windows of the same size resampled (20,000 times, with
  replacement) from the **calibration half of validation**, which the training set never contains
  and which comes from the reference conditions only. No stream or test image enters it. Nulls
  for 25, 50, 75 and 100 images are prepared at fit time; any other size (none is expected) gets
  its own null on first use, from the same calibration distances.
- Drift when the one-sided resampling p-value is below **α = 0.01**.
- The controller's input-drift signal becomes **K-S rule OR nearest-neighbour test**
  (`controller.drift_detector: ks_or_nn`), so every alarm the old rule raised is still raised.
  Every policy that uses the input-drift signal sees it (`drift_only`, `drift_gate`, `shadow`,
  `unc_review`, ShiftGuard and its variants); `static`, `periodic` and DDM do not use it.

**How k, the statistic and α were chosen.** On the VisA tuning seeds 100–102 only, with DINOv2,
eight variants were compared (k ∈ {1, 5}, mean or median, α ∈ {0.01, 0.001}) by `scripts/
design_nn_drift.py`; its output is `results/amendment6/design_tuning_seeds.json`. The chosen
variant raised **no pre-change alarm** and caught each harmful synthetic shift at least as often
as the K-S rule (post-change alarm share: blur 1.00 vs 0.85, contaminated 0.96 vs 0.88, failed
update 0.98 vs 0.90, noise 0.96 vs 0.92, heavy blur 0.98 vs 0.94; benign lighting 0.00 vs 0.00;
prevalence 0.25 vs 0.00). The mean-based variants raised pre-change alarms (0.5–1.6% of checks);
k = 5 raised lighting alarms. Two disclosures: the design table includes `heavy_blur`, which the
first pre-registration held out from design (on tuning seeds only; it is not a confirmatory
result), and no Real-IAD, MVTec AD 2 or KSDD2 data was looked at for the design (the Real-IAD
features exist only, encrypted, in the repository's CI cache).

Every other threshold stays at its frozen VisA value. Nothing is tuned on Real-IAD.

## 3. Runs

Fresh seeds **1000–1009** (never used before) on all four datasets, DINOv2-S/14, detector
`ks_or_nn`, all policies, everything else unchanged:

| Data | Scenarios totalled | As in |
|---|---|---|
| Real-IAD (C1–C3 before, C4–C5 after) | the four external scenarios | Amendment 5 |
| VisA | the confirmatory suite | Amendment 3 |
| MVTec AD 2 (real lighting) | the four external scenarios | Amendments 1 and 3 |
| KSDD2 | the confirmatory suite | Amendment 4 |

VisA and KSDD2 get split columns for the new seeds (`splits_amendment6.csv`; extra columns in the
KSDD2 split file), made by the same code, with the same leakage audit.

## 4. Declared comparisons

**Family A, Real-IAD (Holm-adjusted together)**: the Amendment 5 family, unchanged.

| # | Metric | Comparison |
|---|---|---|
| A1 | harmful updates | `shiftguard` − `drift_only` |
| A2 | cost | `sg_review` − `static` |
| A3 | cost | `sg_review` − `unc_review` |
| A4 | harmful updates | `sg_review` − `drift_only` |

**Family B, do the earlier claims survive the new trigger (Holm-adjusted together)**:

| # | Data | Metric | Comparison |
|---|---|---|---|
| B1 | VisA | harmful updates | `shiftguard` − `drift_only` |
| B2 | VisA | cost | `sg_review` − `static` |
| B3 | MVTec AD 2 | harmful updates | `shiftguard` − `drift_only` |
| B4 | MVTec AD 2 | cost | `sg_review` − `static` |
| B5 | KSDD2 | harmful updates | `shiftguard` − `drift_only` |
| B6 | KSDD2 | cost | `sg_review` − `static` |

**Declared descriptive check (not a test)**: for the never-update policy, the share of
post-change checks in the shifted Real-IAD scenarios that the combined trigger flags, and the
share of pre-change checks it flags on every dataset (false alarms). The new test **is said to
catch the camera change if it flags at least half of the post-change checks** on Real-IAD, and to
be **too noisy if it flags more than 5% of pre-change checks** on any dataset. Both are reported
whichever way they go.

Statistics as in Amendment 3: per seed, totals over the scenarios listed; exact sign-flip test
over ten seeds; 95% bootstrap interval; Holm within each family; Holm p ≥ 0.05 is inconclusive,
not equivalence. Everything else is exploratory and labelled so. Results are reported whichever
way they go, including if the new test does not catch the change, catches it but ShiftGuard still
does not help, or changes an earlier claim.

## 5. Data handling

Unchanged from Amendment 5: no Real-IAD image, file list or feature leaves the CI jobs; features
travel between jobs only in the encrypted Actions cache; only aggregates are published, to the
`amendment6-results` branch.
