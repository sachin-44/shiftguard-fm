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

**Compute.** To be filled in from the CPU rehearsal before any GPU run (below).
