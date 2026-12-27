# The update check (shipped)

`shiftguard.update_check.check` and the API endpoint `POST /update/check` answer one question: should a
retrained candidate replace the deployed model? Until 27 Dec 2026 the checks that later amendments
tested lived only in the experiment code (`clearstream.py`); the served system still used the older
gate. They are now part of the system, unchanged.

Both checks label only items on which the two models disagree, since only there can their errors
differ. Prices are in false alarms (defaults: a miss 10, a label 0.1, a harmful update 25).

| `method` | What it runs | Source |
|---|---|---|
| `exact` (default) | Our rule (Amendment 43): exact hypergeometric bounds at the looks 8, 16, 32, ..., separately where the candidate says defect and where it says good; deploy when the lower bound on the saving over the periods left covers one harmful update; stop when the upper bound cannot, or when the best case no longer pays for the next labels | Amendments 34 and 43 |
| `discern` | DISCERN told the prices (Amendment 41): draws with replacement, predictable plug-in empirical-Bernstein confidence sequence; deploy on SAFE, keep on REGRESSION | Balachandran, arXiv 2609.17560 |
| `auto` | `exact` when a label costs at least 2 false alarms, else `discern` | Amendment 44's crossover; tested as Amendment 46, not supported |

Each check is a copy of the experiment code's decision logic. `tests/test_update_check.py` runs both
codes side by side on 36 worlds per check and requires the same decision and the same number of labels.

## Using it

The call is stateless. Send both models' decisions (True = defect) on the new period's unlabelled items
and the labels gathered so far; the answer is `deploy`, `keep`, or `label` with `next_to_label`, the
item indices to label next. Label them, add them to `labels` and call again. The order of items to label
is fixed by `seed` before any label is seen; the guarantees need that, so keep `seed` fixed for one
check.

```python
from shiftguard.update_check import Prices, check
v = check(champion_says, candidate_says, labels, prices=Prices(label=0.5),
          items_per_period=1600, periods_left=8, decisions=8)
```

```bash
curl -X POST localhost:8000/update/check -H 'content-type: application/json' \
  -d '{"champion_says": [...], "candidate_says": [...], "labels": {"17": true},
       "items_per_period": 1600, "periods_left": 8, "decisions": 8, "prices": {"label": 0.5}}'
python -m shiftguard.update_check demo    # a simulated check, step by step
```

`decisions` is the number of checks that share the error budget over the deployment (the experiments
split it over every period with labels on offer). Not included from the experiment code: training the
candidate (the caller's job), buying its training labels, and skipping a period when the last upper
bound could not pay for any labels (that needs the previous check's answer: keep `saving_hi`).

## Which items to check

Pass the items of the period about to be served (the new lighting, camera or view), not the period just
past, whenever a few of them can be labelled before the rest are served. On Amendment 45's fresh test
this cut our rule's harmful updates per stream by 40% to 71% and its cost by 5% to 9% on the factory
datasets; on yearly census and arXiv streams it made no difference (about 1%). Two tighter bars on the
rule itself (a balanced-accuracy guard and a doubled harm bar) did not cut harmful updates on practice
data (Amendment 47).

## In the controller and the lifecycle demo

The streaming controller's promotion gate has a mode for it: `controller.gate.mode: update_check` in
`params.yaml` (unset = the tuned gate every earlier stage used, which stays the default so that every
earlier run reproduces). In that mode the gate keeps its golden-set and label-noise checks and replaces
the tuned holdout-gain threshold with our exact rule on the holdout's verified images, priced from
`costs` over the batches left.

`make lifecycle` now replays the demo twice on the same seed and streams: `results/lifecycle/` with the
tuned gate (unchanged: on this machine the code gives the same audit log with and without this change)
and `results/lifecycle_update_check/` with the update check. On the dirty-lens stream the tuned gate
promoted a candidate at batch 16 that was rolled back at batch 19; the update check blocks it at batch
16, because even a candidate right on every disagreement could not pay for one harmful update over the
batches left. On the JPEG stream both block the candidate.

## What the tests showed about these checks

With misses at ten false alarms, price-aware DISCERN was 8-10% cheaper than our rule on M2AD at a
label price of 0.1 and our rule was cheaper at 3 (Amendment 44); checking on the period about to be
served helped both (Amendment 45). On fresh seeds and label prices never used before (0.3, 1.5 and 5;
Amendment 46), picking by price was 4% to 9% cheaper than DISCERN alone on all three factory worlds,
but only 3% to 4% cheaper than our rule alone on M2AD (not shown) and 5% dearer on Real-IAD, where our
rule was cheaper at every price. So the system defaults to `exact`; `auto` stays available.
