# Amendment 33: the frozen Amendment 32 method on an unseen dataset (Snapshot Serengeti)

Declared on 26 Dec 2026 (IST), before any Snapshot Serengeti photograph was fetched or embedded and before
any result on it. Every earlier result is kept as reported. Free GitHub CPU runners only. The owner chose
this dataset from three candidates (search notes in the task thread); it is new data, approved by him.

## Why

Amendment 32's test labels had been used in earlier rounds (only its seeds were fresh), so an outside
reviewer can say the method was fitted, round by round, to those two streams. This amendment runs the
method, unchanged, on a collection that no earlier round, design choice or practice run has touched.

## Data (params.yaml `serengeti`)

Snapshot Serengeti via LILA BC (Community Data License Agreement, permissive variant 1.0, which allows this
use), camera traps on a 225-site grid in Serengeti National Park, Tanzania. Read from the metadata alone
(`SnapshotSerengeti_S1-11_v2_1.json`, 7,261,545 annotations, 61 labels): seasons 1 to 11 run from mid-2010
to mid-2016 (season 7 from Jan 2013, season 11 to Jul 2016; a few clocks read 2010-01 or 2018). Periods are
calendar years 2010 to 2015 (2016 holds 26,581 annotations and is left out), so the stream has six
periods and four update decisions, as on the WCS camera traps. The data paper (Swanson et al., 2015)
reports a change of camera models (infrared to incandescent flash, then one model from 2012) and the grid
growing from 200 to 225 sites in 2012.

Labels, fixed by counts in single-label photographs alone: `empty` and the nine most frequent species
present in every year (wildebeest, Thomson's gazelle, zebra, buffalo, hartebeest, elephant, Grant's
gazelle, giraffe, impala); people are withheld by LILA. At most 500 photographs per label and year, a
seeded sample (seed 3333): 30,000 chosen. Photographs are fetched one by one from LILA's public bucket,
resized to 224 x 224 and embedded with the frozen DINOv2-S/14; a fixed hash puts 30% of photographs in the
test split. Only aggregate counts and results are published.

## Method (frozen)

Amendment 32's chosen variant, copied unchanged: `pr_s50_k40_a20` (50 training labels a period, up to 40
labels on the disagreements, exact one-sided bound at level 0.20, deploy only when the lower bound on the
saving over the periods left covers one harmful update, stop probing when the upper bound cannot pay for
another probe). Every stream setting (prices, label budgets, horizon, harm margin, conditions) is
Amendment 26's; the drift and price-check settings are Amendment 30's. Nothing is tuned on this data.

## Test

Targets: the seven most frequent species (wildebeest, Thomson's gazelle, zebra, buffalo, hartebeest,
elephant, Grant's gazelle), one-vs-rest; fresh seeds 3500-3509; four conditions (full or small start,
clean or 25% wrong labels): 280 streams. Every run also includes never updating, RAR, the plain statistical
gate, reject-all, CARA-CT, UPF, ShiftGuard's policies and the hindsight oracle, at the same labels and
prices. The whole test is repeated once on the same seeds on whichever machines GitHub assigns; the repeat
checks that machine differences do not change the result and is not new evidence.

## Declared predictions (family ZG; unit: the seed, 10 seeds, each the mean over the seven targets and four conditions; Wilcoxon, two-sided, Holm over 4)

Cost per stream, the method minus: 1. never updating **lower**; 2. RAR **lower**; 3. the plain
statistical gate **lower**; 4. ShiftGuard's price-checked rule (Amendment 29) **lower**.

Point predictions (outside the family): the method recovers **at least 25%** of the oracle's saving over
never updating; its lower bound lies at or below the true recoverable error in **at least 75%** of probes.

**What counts as failure.** The claim that the method generalises fails if prediction 1 fails (not lower,
or not significant after Holm). If the oracle can save less than 1% over never updating here, prediction 1
still counts as failed, and we will say that this stream gives updating nothing to win. **Supported** if
all four hold with Holm p < 0.05 in the first run. Results are reported as they come, whichever way, in
docs/RESULTS_AMENDMENT_33.md, with the repeat beside them. These are wildlife photographs, not an
inspection line; a pass shows the method transfers to an unseen real stream, not to a factory.
