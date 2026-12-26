# Amendment 32: estimate the recoverable error before deploying an update

Declared on 25 Dec 2026 (IST), after practice runs only and before any test run of this method.
Every earlier result is kept as reported. Free GitHub CPU runners only; no new data.

## Why

The hindsight oracle (docs/RESULTS_ORACLE.md, exploratory) showed that on both long real streams some
updating policy beats never updating at the declared prices: by 52.0 per stream on CLEAR-10 (95% CI
38.8 to 65.3) and 93.0 on the camera traps (78.0 to 116.6), almost all with clean labels and about one
update per stream. ShiftGuard's cost-aware rule recovers none of that (-0.01 and -0.19 of it). The
outside review (25 Dec 2026, section I2) asked for a method that estimates how much error an update
would recover before paying for it. The decision rule itself (deploy when the saving beats the price) is
not new; the contribution claimed here is the estimate of the recoverable error and its uncertainty.

## Method (frozen from here; `src/shiftguard/clearstream.py` `_recover_decide`)

At each period with new images:

1. Buy `s` = 50 training labels from the newest period (wrong at the stream's contamination rate when
   the stream is noisy) and refit a candidate on every training label this policy has bought.
2. On the newest period's remaining unlabelled images, find where the candidate and the deployed model
   disagree (share D, known without labels). Only there can their error rates differ: on a binary task
   exactly one of the two is right on each disagreement, so the recoverable error is
   **D x (2q - 1)**, where q is the share of disagreements the candidate gets right.
3. The saving can be at most D x items per period x periods left, so when that bound is below the price
   of the probe no label is bought. Otherwise label `k` = 40 disagreements drawn at random (verified
   labels) and bound q with an exact one-sided interval at level `a` = 0.20 (when every disagreement is
   labelled the value is exact). The probe's labels also train the next candidate.
4. Deploy only when the lower bound on the recoverable error, times items per period times periods left,
   covers the price of one harmful update (25). Stop buying once the last upper bound over the periods
   left cannot pay for another probe.

Prior work checked: UPF (Regol et al., ICML 2025) forecasts a model's future error from past labelled
errors; CARA-CT and RAR decide from staleness or drift and accuracy drops; a 2026 intrusion-detection
paper (arXiv 2609.04388) gates promotion on a small random labelled probe; active testing (Kossen et al.,
2021) and active model selection label where models disagree to compare them, but not to price an
update in a stream. To our knowledge, labelling only the disagreements to bound the recoverable error
and pricing the update and the probe from that bound has not been run on a deployment stream.

## Practice (seeds 100-102; CLEAR-10 labels baseball, bus, camera; camera-trap labels aepyceros melampus, bos taurus, empty)

Twelve variants were run (`params.yaml` amendment32 design_grid; four `priced` variants were added after
the first practice pass showed label spending outweighing the tiny recoverable errors on CLEAR-10's
practice labels). The rule fixed in code before the first practice run (`recover_check.design`: highest
recovered share of the oracle's saving, averaged over the two streams) picked `pr_s50_k40_a20`.
Mean cost per stream (`results/amendment32/design.json`, 36 streams each):

| Policy | CLEAR-10 | Camera traps |
|---|---|---|
| Hindsight oracle | 153.4 | 819.4 |
| **Recoverable-error estimate (chosen)** | **163.5** | **877.0** |
| Never update | 162.7 | 998.1 |
| ShiftGuard, cost-aware | 162.7 | 1010.2 |
| RAR | 181.1 | 973.2 |
| Plain statistical release gate | 418.7 | 971.1 |

Recovered share of the oracle's saving on practice data: camera traps 0.68 (RAR 0.14, plain gate 0.15),
most of it from one seed (101: -307 per stream against never updating; seeds 100 and 102: -26 and -30).
On CLEAR-10's practice labels the oracle can save only 9.3 per stream, and the method costs 0.8 more
than never updating. On practice data the estimate tracked the true recoverable error on the newest
period's images closely (correlation 0.98 or more for every variant).

## Reruns

Earlier reruns of the same code gave different per-stream costs (docs/RESULTS_ORACLE.md). The cause:
the numerical libraries pick different routines on different processors and the model fit is sensitive
to the last bits. Amendment 32's workflows pin one OpenBLAS routine set (Haswell) and one thread, which
made CLEAR-10 runs identical across twelve GitHub machines and this one; a camera-trap probe still
differs on one processor family (`scripts/determinism_probe.py`, `.github/workflows/determinism_wcs.yml`).
So the test is run **twice**, as two independent dispatches (runs and runs_b); both are reported, and the
spread between them is the reproducibility margin for every number below.

## Test (fresh seeds, never used before)

CLEAR-10 (Amendment 29's streams and test labels: cosplay, dress, hockey, laptop, racing, soccer,
sweater), seeds 3300-3309; camera traps (Amendment 30's streams and test labels: equus quagga, giraffa
camelopardalis, lepus saxatilis, loxodonta africana, madoqua guentheri, papio anubis, phacochoerus
africanus), seeds 3400-3409. **The test labels have been used in Amendments 26 to 31, so the classes are
not untouched; only the seeds are fresh.** A truly untouched test needs a new dataset, which needs the
owner's approval first. Every run also includes never updating, the baselines of Amendment 31,
ShiftGuard's policies and the hindsight oracle, on the same labels and prices.

## Declared predictions (family ZF; unit: the seed, 10 seeds, each the mean over the seven test labels and four conditions; Wilcoxon, two-sided, Holm over 7)

Camera traps, cost per stream, the method minus: 1. never updating **lower**; 2. RAR **lower**;
3. the plain statistical gate **lower**; 4. ShiftGuard cost-aware **lower**.
CLEAR-10, cost per stream, the method minus: 5. RAR **lower**; 6. the plain statistical gate **lower**;
7. never updating: **at most 1% higher** (non-inferiority, one-sided Wilcoxon on the difference minus 1%
of never updating's cost).

Point predictions (outside the family): on the camera traps the method recovers **at least 25%** of the
oracle's saving; the estimate's lower bound lies at or below the true recoverable error in **at least
75%** of probes on each stream (nominal 80%).

**What counts as failure.** The method's claim fails if prediction 1 fails: then estimating the
recoverable error did not beat never updating on a real stream. **Supported** if all seven come out as
predicted with Holm p < 0.05. Results are reported as they come, whichever way, in
docs/RESULTS_AMENDMENT_32.md, for both dispatches.

*Note added after the runs (25 Dec 2026), wording only:* the "two independent dispatches" above are the
same test on the same seeds, run twice on whichever machines GitHub assigned. The repeat checks that
machine differences do not change the result; it is not independent evidence.


*Correction added 26 Dec 2026 (after the runs; the declared test is unchanged):* the "to our knowledge" sentence above is wrong. Labelling only the disagreements to bound one model's gain over another is Kääriäinen's (2005) identity, used by ease.ml/ci (Renggli et al., 2019) and DISCERN (Balachandran, arXiv 2609.17560, 2026), which certifies a given candidate from disagreement labels with anytime-valid verdicts. What this amendment adds is pricing the decision whether to buy the update at all; see `docs/NOVELTY_CHECK.md`.
