# Amendment 5 to the pre-registration (dated 17 December 2026, IST)

Written and committed **before** any Real-IAD image was downloaded, any feature computed or any
policy run on it. The commit that adds this file is the record. Everything earlier stays reported
unchanged.

## 1. Why

The real-shift evidence so far is MVTec AD 2 (real lighting changes, one backbone) and a transfer
test on KolektorSDD2 (a new product, no shift). A reviewer can fairly say that one kind of real
shift is thin. Real-IAD (Wang et al., CVPR 2024; Hugging Face dataset `Real-IAD/Real-IAD`,
licence CC BY-NC-SA 4.0, released for research only) photographs every physical object from five
fixed camera positions (C1 to C5), across 30 object categories. Training on some camera positions
and deploying on the others is a **real, recorded viewpoint shift**. The plan below is the one
written in `docs/REAL_IAD_ACCESS.md` before access was granted: train on positions 1 to 3, deploy
on 4 and 5.

## 2. Protocol (no new parameters)

- **Data**: the 256-pixel release (`realiad_256`), **all 30 categories** (no category is picked or
  dropped by us), every image that the official per-image annotation files (`realiad_jsons`) list,
  train and test lists pooled as for KSDD2. An image is defective when its annotation's anomaly
  class is not `OK`. Images are resized to 224 × 224 like every other dataset here.
- **Scenes**: the five photographs of one physical object form one scene, so a split never puts the
  same object in two places (as for MVTec AD 2's lighting conditions).
- **Reference and shifted views**: positions **C1, C2, C3** are the reference ("before") world:
  the champion's training, calibration and golden-gate images, the drift reference and the
  pre-change stream. Positions **C4, C5** are the shifted ("after") world: the post-change stream
  and the post-change oracle. This is the existing external-world code of Amendment 1 with the
  condition column holding the camera position; the scenario names (`ext_stable`, `real_lighting`,
  `real_lighting_contaminated`, `real_lighting_failed_update`) are reused unchanged and mean "real
  viewpoint change" here.
- **Splits**: fresh seeds **900–909**, the same fractions and stratification (category and label)
  as every other dataset, scenes kept whole.
- **Features**: frozen DINOv2-S/14 at the pinned revision and weight checksum, the same recipe as
  VisA, MVTec AD 2 and KSDD2.
- **Thresholds**: DINOv2's frozen VisA thresholds, **transferred unchanged**; nothing is tuned on
  Real-IAD.
- **Policies, stream, costs, statistics**: unchanged from Amendment 4 (all policies).
- **Order of work**: (a) an inspection job reads only the annotation files and one category's
  archive and records their structure (counts, field names, file-name patterns); (b) if the
  structure differs from what this section assumes, a dated data note below says what changed,
  before any feature exists; (c) features; (d) the suite on seeds 900–909.

## 3. Declared comparisons (Real-IAD, seeds 900–909, Holm-adjusted together)

The same family of four as Amendment 4, totalled over the four scenarios:

| # | Metric | Comparison |
|---|---|---|
| 1 | harmful updates | `shiftguard` − `drift_only` |
| 2 | cost | `sg_review` − `static` |
| 3 | cost | `sg_review` − `unc_review` |
| 4 | harmful updates | `sg_review` − `drift_only` |

Everything else is exploratory and labelled so. Results are read as in Amendment 3, section 4,
and reported whichever way they go, including if ShiftGuard does not help here.

## 4. Data handling (licence and the authors' terms)

Real-IAD is research-only and was obtained through the author's own gated Hugging Face access. So:

- No Real-IAD image, file name list, manifest or feature file is committed, published as a release
  or uploaded as a workflow artifact. Jobs download the archives with the `HF_TOKEN` repository
  secret (never printed) and delete them after use.
- Features computed in one job are passed to later jobs only through the repository's Actions
  cache, **encrypted** with a key that only the repository's own workflows hold.
- Only aggregate results are published (per-run cost and error counts, the same columns as
  `runs.csv` elsewhere), plus counts of images per category, camera position and label, hashes for
  provenance, and the inspection summary (structure only).
- Anyone with their own Real-IAD access can reproduce every number with
  `.github/workflows/amendment5.yml` and their own token.

## Data note (added 17 Dec 2026, 23:25 IST, after the inspection job and before any feature or policy run)

The inspection job (run 50117670375; structure only, published as `inspect/main/realiad_inspect.json`
on the `amendment5-results` branch) found the layout this amendment assumed, with three points
worth recording. Nothing in the protocol changes.

- The annotation archive holds six annotation sets of 30 files each. The declared one,
  `realiad_jsons` (fully annotated), is used; the semi-supervised variants are not.
- Labels are per image. For one category checked (audiojack, 1,010 objects × 5 camera positions),
  406 objects have some views labelled defective and others `OK`: a view in which the defect is not
  visible is labelled normal. The declared rule (label from each image's own annotation) is used
  as written. Scenes keep all five views of an object in one split, so no object is split across
  training and evaluation either way.
- Category archives also contain the defect masks as `.png` files. Only the images that the
  annotation lists are read, so masks are ignored. Every annotated image of the checked category
  was found in its archive.
