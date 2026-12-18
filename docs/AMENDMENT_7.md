# Amendment 7 to the pre-registration (dated 18 December 2026, IST)

Written and committed **before** any M2AD image was downloaded, decoded or embedded, and before any
policy was run on it. The commit that adds this file is the record. Every earlier result,
Amendments 5 and 6 included, stays reported unchanged.

## 1. Why

Amendment 6's drift test (`NNDriftMonitor`, combined trigger `ks_or_nn`) was **designed after
seeing** Amendment 5's failure on Real-IAD. Its settings were chosen on the VisA tuning seeds only,
and it was then run on fresh seeds, but the idea behind it came from the Real-IAD camera change, so
its success there is weaker evidence than a success on data that played no part at all. The
author asked for this caveat to be fixed. The design history cannot change, so this amendment
tests the **frozen** check, unchanged, on real camera and lighting changes that neither the check,
the controller nor any threshold has ever seen.

No untouched Real-IAD data is left: Amendment 5 used all 30 categories and all five camera
positions. So a new dataset is used.

## 2. Data: M2AD

M2AD (Cheng et al., 2025, arXiv 2505.10996; Hugging Face dataset `ChengYuQi99/M2AD`; the dataset
card states the Apache-2.0 licence) photographs 999 physical specimens of 10 object categories
from **12 camera views under 10 illuminations** (120 recorded view-illumination configurations,
about 120,000 images). It was chosen because it is the only public dataset found that records
both camera and lighting changes for every object and needs no access request. Alternatives
considered: MANTA (five views, no lighting change, non-commercial licence) and new Real-IAD parts
(none left). Nobody working on this project has looked at an M2AD image or result.

- **All 10 categories and every image** listed for them, none picked or dropped by us.
- **Scenes**: all images of one physical specimen form one scene, so a split never puts the same
  specimen in two places.
- **Labels**: from each image's own annotation where the dataset gives one per image; otherwise
  the specimen's label. The inspection (section 5) records which applies.
- Images are resized to 224 × 224 and embedded with frozen DINOv2-S/14 at the pinned revision and
  weight checksum, the same recipe as every other dataset here.

## 3. Two worlds, fixed now by the dataset's own numbering

Each world is the existing external-world code of Amendments 1 and 5 (reference conditions before
the change, the others after it; the scenario names `ext_stable`, `real_lighting`,
`real_lighting_contaminated` and `real_lighting_failed_update` are reused unchanged):

| World | Before the change | After the change | Kind of shift |
|---|---|---|---|
| `m2ad_view` | views 1–6, every illumination | views 7–12, every illumination | camera |
| `m2ad_light` | illuminations 1–5, every view | illuminations 6–10, every view | lighting |

The halves follow the dataset's own index order and are fixed here, before any image is seen. If
the numbering starts at 0 or uses names, the first half in the dataset's own sorted order is the
reference; the data note records the mapping. Nothing is chosen by looking at images.

## 4. Everything else is frozen

Exactly as committed in `9150812`: the nearest-neighbour test (k = 1, median, null from the
calibration half of validation, 20,000 resampled windows, α = 0.01), the combined trigger
`ks_or_nn`, the K-S rule, controller rules R1–R6, the promotion gate, the stream (24 batches of 25,
change at batch 8), costs, all policies, and DINOv2's frozen VisA thresholds, transferred
unchanged. **No parameter is chosen, tuned or checked on M2AD.** Splits use the same fractions and
stratification (category and label) on fresh seeds **1100–1109**, never used before.

## 5. Order of work

1. This commit.
2. An inspection job reads only the annotation archive, the zip directory of one category and the
   size of one image, and records structure only (counts, field names, file-name patterns with
   digits masked, the distinct values of each number in those patterns). No image is embedded and
   no policy is run. If the dataset turns out to be gated, work stops and the owner is asked first.
3. A dated data note below records the structure, the view and illumination mapping, the label
   rule that applies and the pinned dataset revision, together with the code that reads it,
   **before any feature exists**.
4. Features, one job per category.
5. Both worlds on seeds 1100–1109, detector `ks_or_nn`, all policies.

## 6. Declared tests

**Family C: does the frozen check catch the change? (two tests, Holm-adjusted together)**

For each world, per seed: the share of post-change drift checks flagged by the combined trigger
for the never-update policy on the three shifted scenarios, minus 0.5. One-sided exact sign-flip
test over the 10 seeds (all 1,024 sign patterns), H1: the mean exceeds 0 (the check flags more
than half of the post-change checks). The check **catches** a world's change when the
Holm-adjusted p is below 0.05. It is **too noisy** on a world when more than 5% of its pre-change
checks (all four scenarios, pooled) are flagged; this bound is descriptive, as in Amendment 6.
The caveat counts as cleared for a kind of shift only when its world is caught and not too noisy.
The K-S rule alone is reported beside it.

**Family D: do the controller's claims hold on this new data? (eight tests, Holm-adjusted
together)** The four comparisons of Amendments 5 and 6, totalled over the four scenarios, in each
world:

| # | Metric | Comparison |
|---|---|---|
| 1 | harmful updates | `shiftguard` − `drift_only` |
| 2 | cost | `sg_review` − `static` |
| 3 | cost | `sg_review` − `unc_review` |
| 4 | harmful updates | `sg_review` − `drift_only` |

Everything else is exploratory and labelled so. Results are reported whichever way they go. If
the check misses a world's change, the caveat stands for that kind of shift and the paper says so.

## 7. Data handling

The images are not committed, published as a release or uploaded as a workflow artifact. Jobs read
them straight from Hugging Face (no token, no account) and keep nothing but features, which move
between jobs only through the repository's Actions cache. Only aggregates are published: per-run
cost and error counts (the same columns as `runs.csv` elsewhere), trigger rates, counts of images
per category, view, illumination and label, hashes for provenance, and the inspection summary
(structure only). Everything runs on GitHub's free CPU runners for this public repository.

## Data note (added 18 Dec 2026, about 20:00 IST, after the inspection job and before any feature or policy run)

The inspection job (run 50311517171; structure only, published as `inspect/main/m2ad_inspect.json`
on the `amendment7-results` branch) found the following. Nothing in the protocol changes; this
note only fills in what section 3 left to the dataset's own numbering.

- **Access**: the dataset is not gated and not private; its card states Apache-2.0. Revision
  `05abc5d03167354a7ef98541236b5c0bd00abadf` is pinned in `params.yaml`.
- **Annotation**: `jsons.zip` holds one file, `meta_unsupervised.json`, with `train` and `test`
  lists per category (pooled, as for Real-IAD): 119,760 entries in all (12,000 per category, 11,880
  for Dice and Holder). Each entry has `img_path`, `view`, `illumination`, `object_name`,
  `object_anomaly` and `image_anomaly`.
- **Label rule**: the annotation gives a per-image label (`image_anomaly`), so that is used, as
  section 2 declared. The specimen's label (`object_anomaly`) is kept in the manifest and counted,
  not used.
- **Views and illuminations**: image files are named `<category>/<Good|NG>/<specimen>/A<angle>_I<n>.png`.
  The 12 views are camera angles A000, A030, …, A330 (30° apart); the 10 illuminations are
  I01–I10. So, by section 3: `m2ad_view` has **A000–A150 before** and **A180–A330 after** (every
  illumination in both); `m2ad_light` has **I01–I05 before** and **I06–I10 after** (every view in
  both).
- **Scenes**: the specimen folder (`<category>/<Good|NG>/<specimen>`): 120 images per specimen.
- **Images**: 1024 × 1024 RGB PNG. The category archives also hold defect masks (`GT/…_mask.png`,
  `…_seg.png`); only the images that the annotation lists are read, so masks are ignored.
- **Reading**: each archive (15–18 GB) is read with ranged requests through `huggingface_hub`'s
  file system, member by member, and nothing is written to disk but features.

## Correction note (18 Dec 2026, after the results; nothing above is edited)

Section 2 cites the M2AD paper as "Cheng et al., 2025". Its first author is Yunkang Cao: Cao, Cheng,
Xu, Zhang, Sun, Tan, Zhang, Huang and Shen, *Visual Anomaly Detection under Complex
View-Illumination Interplay: A Large-Scale Benchmark*, arXiv:2505.10996, 2025. "Cheng" is the
Hugging Face account name (`ChengYuQi99`). The docstring of `src/shiftguard/m2ad.py` has the same
slip and is left as run, so the code at the run commits stays the code that produced the results.
The dataset, revision, worlds, seeds and tests are unaffected.
