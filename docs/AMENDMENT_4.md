# Amendment 4 to the pre-registration (dated 17 December 2026, IST)

Written and committed **before** any model or policy was run on the dataset it names. The commit
that adds this file is the record. Everything earlier stays reported unchanged.

## 1. Why

All confirmatory VisA results come from one image source, and MVTec AD 2 (real lighting) uses
one backbone. A reviewer can fairly say the findings may be specific to VisA's six products.
KolektorSDD2 (ViCoS, University of Ljubljana; Božič, Tabernik and Skočaj, 2021) has 3,335 colour
images of electrical commutators photographed by a visual inspection system on a real production
line, with pixel masks for 356 defective images. It is freely downloadable under
CC BY-NC-SA 4.0 (research, non-commercial). It is **not** a real-shift dataset: its images were
captured under one controlled set-up. It therefore tests whether the findings transfer to a
different product, a different camera and a different defect type, under the same shift suite;
it does not replace MVTec AD 2 as the real-shift evidence.

## 2. Protocol (no new parameters)

- **Data**: the official train and test folders are pooled; an image is defective when its mask
  has a non-zero pixel; images are resized to 224 × 224 like VisA. Splits for fresh seeds
  **800–809** use the same fractions, stratification by label, near-duplicate grouping and leakage
  audit as VisA (`src/shiftguard/ksdd2.py`). The archive is downloaded from the official link in
  each job and its SHA-256 recorded; the images are not redistributed.
- **Features**: frozen DINOv2-S/14 at the pinned revision and weight checksum, for the same nine
  image variants (same shift code and strengths).
- **Thresholds**: DINOv2's frozen VisA thresholds and periodic interval, **transferred
  unchanged**; nothing is tuned on KSDD2.
- **Policies, scenarios, stream, costs, statistics**: unchanged from Amendment 3 (all policies,
  including `sg_review`, `ddm` and `ddm_gate`).
- If the leakage audit fails on KSDD2 (as it did for one VisA product before any run), we report
  it and the largest near-duplicate group, and we do not run the suite until the cause is stated.

## 3. Declared comparisons (KSDD2, seeds 800–809, Holm-adjusted together)

| # | Metric | Comparison |
|---|---|---|
| 1 | harmful updates | `shiftguard` − `drift_only` |
| 2 | cost | `sg_review` − `static` |
| 3 | cost | `sg_review` − `unc_review` |
| 4 | harmful updates | `sg_review` − `drift_only` |

Everything else is exploratory and labelled so. Results are read as in Amendment 3, section 4,
and reported whichever way they go.

## Data note (added 17 Dec 2026 IST, before any KSDD2 feature or policy run)

The first data build stopped because the official archive contains stray files named
`<name> (copy).png` that have no `_GT.png` mask of their own. The build now skips any image whose
name contains ` (copy)` and lists every skipped file in `results/leakage_audit_ksdd2.json`
(`skipped_copy_files`). Any other image without a mask still stops the build. No result existed when
this change was made.
