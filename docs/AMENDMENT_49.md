# Amendment 49: the update decision when the candidate is a fine-tuned image model

Committed before any run of this amendment (the CPU rehearsal below excepted, which uses practice seed
100 at a toy size and whose numbers are not used). The full runs need GPU hours, which are the user's to
give; nothing here runs on a GPU until then.

**Why.** Every result so far refits a small head on frozen features, where an update changes little and
harms little; there, price-aware DISCERN beats our priced rule at ordinary label prices (Amendments 41,
43, 44, 48). The fresh strict review of 28 Dec (docs/REVIEW_2026-12-28_benchmark.md) named updates of
the image model itself as the setting that matters in practice and the one we had not tested. A
fine-tuned candidate moves more, so an update can gain more and harm more. If pricing the harm pays
anywhere, it should be here.

**Design** (`src/shiftguard/ftstream.py`). M2AD lighting (10 periods) and M2AD views (12 periods), all
ten categories, fresh seeds 8400 and 8401: 40 streams. Periods, scene split and the first period's
fit/calibration/golden split as in Amendment 45 (lag 1: labels and checks on the period just past).
Each period buys 50 training labels; the candidate is trained on the first period's fit images plus
every label bought so far, two ways on the same images and labels: (ft) DINOv2 ViT-S/14 fully
fine-tuned with a linear head, Amendment 17's chosen recipe (learning rate 3e-6, 3 epochs, batch 32);
(fz) the usual logistic head on the frozen DINOv2 features. Each candidate is Platt-calibrated and
thresholded on the calibration images. Policies, for each kind: never update, always update, our rule
and price-aware DISCERN through the shipped update_check library (misses at ten false alarms, label
0.1, harmful update 25, 1,600 items per period), and the hindsight oracle over the candidate sequence.
Same for every policy and both kinds: one candidate sequence; a check's labels are used only for the
check; "always update" pays the same 50 labels per period.

**Test (family ZT, Holm over four, Wilcoxon over the 20 units of one category on one seed per world).**
1. and 2. With fine-tuned candidates, our rule costs less than price-aware DISCERN on M2AD lighting and
   on M2AD views.
3. and 4. With fine-tuned candidates, the oracle's saving over never updating is larger than with
   frozen-head candidates, on each world (paired by unit).

Supported if all four hold. For the main-conference route, what matters is 1 and 2: holding would be
the first setting where the priced rule beats DISCERN at an ordinary label price. Reported beside the
tests, not tested: each policy's share of the oracle's saving, harmful updates and labels per stream,
for both kinds. Failure: any prediction not holding, reported as it falls.

**Compute.** CPU rehearsal (workflow run 52369452134, practice seed 100, M2AD lighting, Bird, 24
images per period and split, one epoch, 10 labels per period; its costs are not used): the whole
pipeline ran end to end, 9 candidates of each kind, 38 to 55 seconds per fine-tuned candidate (training
plus scoring 480 images) and 40 seconds to embed. A full stream scores about 12,000 images per
candidate and trains on about 500 to 950 images for 3 epochs. From Amendment 16's measured CPU speed
(61 ms per image to score) and a GPU being some 30 to 50 times faster for this model, one candidate
takes roughly 30 to 60 seconds on a T4 or P100, one stream (9 or 11 candidates plus loading the
images) about 6 to 12 minutes, and all 40 streams **about 5 to 8 GPU hours; allow 10**. This is an
estimate, not a measurement: the first stream on the GPU will be timed and the rest stopped if one
stream takes over 20 minutes. Kaggle's free allowance (30 GPU hours a week) would cover it.

**How to run it** (`scripts/kaggle_amendment49.py`). On a GPU machine with a copy of this repository:
install `requirements.lock` (keeping the machine's own GPU PyTorch; do not install requirements-torch.txt, which is the CPU build), then `python scripts/kaggle_amendment49.py --part 0 --parts 4` and so on for
parts 1 to 3 (about 2 to 3 hours each, resumable). M2AD is read from its public Hugging Face page; no
token is needed. Only `results/amendment49/decide_part*.csv` (costs per period and policy) comes back
into the repository; per-image scores stay on the machine.

**The user's steps** (none is taken until he says so): give the GPU hours; put a copy of this private
repository on the GPU machine, either by uploading a downloaded zip of it as a private Kaggle dataset or
by adding a read-only GitHub token as a Kaggle secret; start the four parts; bring back the four
`decide_part*.csv` files (or let a session push them).

## Addendum of 29 Dec 2026, committed before any GPU run

Written after the user's brief of 29 Dec made safe updating the centre of the project and the faculty's
title report asked for static and fine-tuning baselines. Nothing below was chosen after seeing a result:
no run of this amendment beyond the toy CPU rehearsal exists.

**A third candidate kind.** (lora) the same DINOv2 ViT-S/14 with rank-8 LoRA adapters and a linear
head, Amendment 17's chosen LoRA recipe (grid g4: learning rate 3e-4, 6 epochs, batch 32), trained on
the same images and labels as (ft) and (fz). The comparison is then frozen head, LoRA and full
fine-tuning, each with never update as the static baseline, on the same streams.

**Safety endpoints** (reported for every kind and policy; denominators stated with each figure).
For each decision period, the candidate is called *harmful* if, promoted, its balanced accuracy on
that period's test images would fall more than 0.01 below the model serving before the decision, and
*useful* if it would rise more than 0.01; this is recorded whether or not the policy promoted it.
1. P(promote | harmful candidate): promotions of harmful candidates / harmful candidates.
2. P(harmful | promote): harmful promotions / promotions.
3. Useful-candidate recall: promotions of useful candidates / useful candidates.
4. Harmful updates per stream, and the share of streams with at least one harmful update.
5. Labels and cost per stream, and the share of the oracle's saving, as declared above.
Never update has no promotions; it is never called safer for that alone, and every safety comparison is
read beside useful-candidate recall.

**Two more predictions, added to family ZT (Holm over six).**
5. and 6. With fine-tuned (ft) candidates, our rule makes fewer harmful updates per stream than
   price-aware DISCERN, on M2AD lighting and on M2AD views (one-sided Wilcoxon over the 20 units of
   each world, units as above). Basis: Amendment 48, where DISCERN made 2 to 3 times as many harmful
   updates on M2AD. A pass is claimed as "safer" only if our rule's useful-candidate recall is no more
   than 10 points below DISCERN's on that world; otherwise it is reported as "fewer harmful updates at
   the price of missing useful ones".

**Run order and guards.** Streams run seed by seed (all of seed 8400 first), so a run cut short leaves
whole seeds. The run stops after its first stream if that stream took over 20 minutes, and starts no
new stream after 9 hours; the total stays within about 10 GPU hours unless the user agrees to more. If
only seed 8400 finishes, the tests run over its 10 units per world and are reported as such.

**Where it runs.** A private notebook on the user's Kaggle account, with this repository's code as a
private Kaggle dataset (no data, tokens or results inside). M2AD is read from its public Hugging Face
page. The per-period decision table comes back through the run's log (gzipped, between two marker
lines) and is committed under results/amendment49/.
