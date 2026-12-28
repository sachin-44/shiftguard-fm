# End-to-end check of the shipped system (27-28 Dec 2026)

Written before the fresh-seed run below; the seen-seed numbers were computed first and are marked.

**What is compared.** The streaming controller on the VisA camera streams (all ten scenarios, DINOv2,
`simulate.run_policy`, policy `shiftguard`), with its promotion check set three ways:
- `tuned`: the old default, the tuned holdout-gain gate every earlier stage used;
- `update_check`: the shipped default (`params.yaml: serving`), our exact rule on the held-out recent
  labels, because on these streams a requested label comes back two batches later (the period-just-past
  fallback);
- `served`: the same, when labels for the coming four batches (100 items) can be had in time
  (`served_label_delay: 0`), so the check runs on the period about to be served.

**Seen seeds (already used: the confirmatory seeds 400-409, 100 runs each; results/system_e2e/summary_400-409.json).**

| gate | cost per run | harmful updates | promotions | rollbacks | blocked |
|---|---|---|---|---|---|
| tuned (old default) | 107.63 | 2 | 15 | 4 | 8 |
| update_check (shipped default) | 107.54 | 0 | 1 | 1 | 26 |
| served | 106.96 | 0 | 4 | 3 | 21 |

**Fresh check, declared now (seeds 9100-9109, never used before; exploratory, no Holm family).**
Predictions, summed over the 100 runs of each gate: (1) the shipped default costs at most 1% more than
the old default; (2) it makes no more harmful updates; (3) it makes no more rollbacks.

## Result of the fresh check (seeds 9100-9109; `scripts/system_e2e.py`, results/system_e2e/)

**2 of 3 predictions held.**

| gate | cost per run | harmful updates | promotions | rollbacks | blocked |
|---|---|---|---|---|---|
| tuned (old default) | 120.51 | 0 | 15 | 4 | 9 |
| update_check (shipped default) | 121.73 | 0 | 5 | 2 | 22 |
| served | 121.42 | 0 | 7 | 3 | 20 |

1. Cost at most 1% higher: **not held**. The shipped default cost 1.01% more (1.22 per run; dearer in 7
   runs, cheaper in 1, equal in 92; paired Wilcoxon p = 0.039), almost all of it on heavy blur
   (161.2 against 172.3), where updates the tuned gate let through paid off.
2. No more harmful updates: **held** (0 and 0).
3. No more rollbacks: **held** (2 against 4).

Checking on the coming batches did not change the picture on these streams (0.75% dearer than the old
default; cheaper in 1 run, dearer in 15).

## What this means for the default

On these short simulated streams (24 batches of 25 images) the new check behaves almost like never
updating and costs about 1% more than the tuned gate, with fewer rollbacks. On the long real streams it
was built for, the same rule cost 14% to 26% less than the tuned gate on Amendment 45's fresh seeds
(M2AD lighting and views, Real-IAD, census, arXiv). The shipped default is the new check
(`params.yaml: serving.gate_mode`); a deployment like the VisA simulation, with short horizons and small
batches, does slightly better with `gate_mode: tuned`, one setting away.


## Final declared check (seeds 9200-9219, declared 28 Dec 2026 before any run)

The weakness study (28 Dec) asks for one last test of the shipped system on seeds never used, with
every claim in one family and nothing changed after seeing results. Code and settings as at this
commit. Twenty seeds (200 runs per gate), so a 1% difference is easier to see than with ten.

Family SE (Holm over three; unit = one run, paired by seed and scenario; Wilcoxon signed-rank):
1. The shipped default (`update_check`) costs at most 1% more than the old tuned gate (non-inferiority:
   one-sided test on cost difference minus 1% of the tuned gate's cost, below zero).
2. The shipped default makes no more harmful updates than the tuned gate (one-sided, fewer or equal:
   held if its total is at most the tuned gate's and the test of "more" is not significant).
3. The shipped default makes no more rollbacks than the tuned gate (same form as 2).

Supported if all three hold. Reported beside them, not tested: the `served` gate. The earlier fresh check
(seeds 9100-9109) failed prediction 1 at +1.01%; this check can repeat or reverse that.

Note added before any result of this check was seen (28 Dec, while the runs were going): on the earlier
seeds 9100-9109 this declared test of prediction 1 would pass even though the total cost there was
1.01% higher, because most paired runs are equal and the signed-rank test asks about the typical run,
not the total. So the total-cost ratio is reported beside it, and prediction 1 is read as held only if
the test passes and the total is at most 1% higher. Analysis: `PYTHONPATH=src python scripts/system_e2e.py
analyse 9200-9219`.

## Result of the final declared check (seeds 9200-9219; results/system_e2e/analysis_9200-9219.json)

**Supported: 3 of 3 predictions held.**

| gate | cost per run | harmful updates | promotions | rollbacks | blocked |
|---|---|---|---|---|---|
| tuned (old default) | 110.41 | 3 | 43 | 15 | 20 |
| update_check (shipped default) | 109.81 | 1 | 6 | 4 | 69 |
| served (not tested) | 110.05 | 0 | 4 | 3 | 71 |

1. Cost at most 1% higher: **held**. The shipped default cost 0.54% less in total (0.59 per run), and
   the declared test passed (Holm p < 0.001).
2. No more harmful updates: **held** (1 against 3).
3. No more rollbacks: **held** (4 against 15).

Across the two fresh checks (30 seeds, 300 runs per gate), the shipped default costs about the same as
the old gate (+1.01% on 9100-9109, -0.54% on 9200-9219) and promotes far less, with fewer rollbacks
both times and harmful updates no higher.
