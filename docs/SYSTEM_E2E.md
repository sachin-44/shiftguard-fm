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

**Seen seeds (already used: the confirmatory seeds 400-409, 100 runs each).**

| gate | cost per run | harmful updates | promotions | rollbacks | blocked |
|---|---|---|---|---|---|
| tuned (old default) | 107.63 | 2 | 15 | 4 | 8 |
| update_check (shipped default) | 107.54 | 0 | 1 | 1 | 26 |
| served | 106.96 | 0 | 4 | 3 | 21 |

**Fresh check, declared now (seeds 9100-9109, never used before; exploratory, no Holm family).**
Predictions, summed over the 100 runs of each gate: (1) the shipped default costs at most 1% more than
the old default; (2) it makes no more harmful updates; (3) it makes no more rollbacks.
