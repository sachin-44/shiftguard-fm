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
