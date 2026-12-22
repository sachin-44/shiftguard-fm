# Amendment 26: ShiftGuard on a real, ten-year, time-ordered stream (CLEAR-10)

Declared on 23 Dec 2026 (IST), before any run on its test classes and seeds (seeds 2800–2809). Every
earlier result is kept as reported. Free GitHub CPU runners only; no GPU hours. CLEAR-10 (CC BY 4.0,
public on Hugging Face, pinned revision) was used with the project owner's agreement; only frozen DINOv2
features and per-period aggregates are kept, never the images.

## Why

Every real shift so far was a single change (a new camera, new lighting). A reviewer can fairly ask how
the system behaves on real data that drifts slowly over years. CLEAR-10 holds Flickr photos of 11
everyday object classes uploaded from 2004 to 2014, in 11 time periods (one unlabelled, ten labelled;
about 3,300 training and 550 test images per period). **These are everyday photos, not an inspection
line**; each class is treated as one rare "defect" against the other ten (prevalence 1 in 11).

## Design (frozen from here; `src/shiftguard/clearstream.py`)

A frozen DINOv2-S/14 head (the same recipe as everywhere else) is deployed after period 1 and then
lives through periods 2 to 10 in upload order, scored each period on that period's test images, which
no policy ever sees. At the start of each period from 3 on, every updating policy buys the same 200
labels from the previous period's training images; one candidate is refitted on the first labelled set
plus every label bought so far. Gated policies also buy 120 verified holdout labels from the previous
period and decide whether to deploy it. Policies: **no update**, **update every period**, the
**ShiftGuard gate** (tuned, frozen thresholds), the **calibrated gate** (Amendment 21) and the
**certified gate** (Amendment 23). Declared costs as everywhere (error 1 per item over 1,600 items per
period, label 0.1, harmful update 25); a harmful update is a deployed new model whose balanced accuracy
on that period's test images is more than 0.01 below the model it replaced.

Four conditions: two starts (**full**: 60/20/20% of period 1's ~3,300 training images to fit, calibrate
and the golden check; **small**: a first labelled set of 200, 100 and 100) crossed with **clean** labels
and labels with **25% flipped**. The holdout labels are always correct.

Practice classes baseball, bus and camera with seeds 100–102 (`results/amendment26/design.json`,
per stream of nine periods):

| Practice | No update | Update every period | ShiftGuard gate | Certified gate |
|---|---|---|---|---|
| full/clean: BA; cost | 0.974; 109.0 | 0.976; 284.1 | 0.976; 377.7 | 0.974; 365.0 |
| full/noisy: BA; harmful | 0.975; 0 | 0.930; 2.33 | 0.975; 0 | 0.975; 0 |
| small/clean: BA; harmful | 0.944; 0 | 0.949; 1.00 | 0.956; 0.67 | 0.944; 0 |
| small/noisy: BA; harmful | 0.921; 0 | 0.836; 2.33 | 0.921; 0 | 0.921; 0 |

The small start was added after the full start showed that the frozen model barely drifts over ten
years, so that updates have something to gain; both are reported. The test uses the seven other
classes (cosplay, dress, hockey, laptop, racing, soccer, sweater) and **fresh seeds 2800–2809**.

## Declared predictions

Family Y (unit: the seed, 10 seeds, each the mean over the seven classes; Wilcoxon signed-rank,
two-sided, Holm over 4):

1. small/clean, balanced accuracy: ShiftGuard gate − no update **higher**;
2. small/clean, balanced accuracy: ShiftGuard gate − update every period **higher**;
3. small/noisy, harmful updates: ShiftGuard gate − update every period **lower**;
4. full/noisy, harmful updates: ShiftGuard gate − update every period **lower**.

**Supported** if all four come out as predicted with Holm p < 0.05.

## What would count against us, disclosed now

- **Not updating is likely to be the cheapest policy in every condition.** On practice classes it was
  2.0 to 3.5 times cheaper than any gate, because the labels a gate buys cost more than the errors the
  updates save at these prices. We report cost for every policy and condition, and we expect that a
  stream like this one does not justify buying labels.
- With the full start, updates change balanced accuracy by about 0.002; the gate's value there is only
  protection against wrong labels.
- The ShiftGuard gate still made harmful updates with the small start (0.67 per stream on practice
  classes).
- The certified gate never promoted on practice classes: 120 holdout images hold about 11 examples of
  the target class, too few for its test. We report it.
- 22 of the 39,050 images could not be read and are left out (39,028 kept); the counts are in the manifest.
