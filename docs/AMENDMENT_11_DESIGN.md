# Amendment 11 design attempt: retraining on far fewer labels (stopped at design, no fresh-seed run)

Written on 19 Dec 2026. No seed outside the tuning seeds 100–102 was used, and no fresh-seed test was
declared or run, because every design lost on the tuning seeds. Every earlier result stands.

## Question

Amendment 10 found that over a long deployment, retraining triggered by cost evidence (`sg_cost`)
beats the review rule with labels on VisA and KSDD2, but that the rule which buys no monitoring
labels (`static_free`) is cheaper than every policy that buys them. Can a controller that buys far
fewer labels beat `static_free`?

## Designs tried (72-batch streams, VisA with CLIP, the combination where retraining helped most)

Cost per run, mean over tuning seeds 100–102 and all scenarios. Labels are bought at the declared
price of 0.1, equal to the price of a review.

| Design | Labels per run | Cost per run |
|---|---|---|
| `static_free` (the rule, no labels) | 0 | 136.7 |
| `sg_cost` (labels at rate 0.5, Amendment 10) | 903 | 198.5 |
| `sg_lean`, labels at rate 0.2, label windows widened 2.5 times | 361 | 155.3 |
| `sg_lean`, labels at rate 0.1, label windows widened 5 times | 181 | 149.6 |
| `sg_demand` (no labels until a drift episode, one investigation each) | 154 | 152.2 |

`sg_lean` keeps `sg_cost` but buys verified labels at a lower rate and widens every label window so it
holds as many labels as at the protocol's rate. With fewer labels, fewer candidates passed the gate
(0.04 promotions per run at rate 0.1 against 0.60 for `sg_cost`), so the errors saved shrank faster
than the label spend.

## Why the round was stopped

On CLIP, retraining with labels at rate 0.5 saved about 28 per run in errors and reviews against the
rule without labels, while those labels cost about 90. No lower label rate kept enough of that saving
to pay for itself. A post hoc analysis of the Amendment 10 fresh-seed runs (in
`docs/RESULTS_AMENDMENT_10.md`) gives the price of a verified label at which `sg_cost` would only
break even with `static_free`: at most about a third of the declared price, on VisA with CLIP, and
below zero on MVTec AD 2, Real-IAD and M2AD. Running a fresh-seed test of a design that already loses
on the tuning seeds would only confirm the loss, so none was declared.

The policy `sg_lean` stays in `src/shiftguard/simulate.py` for the record (parameter
`amendment11.label_rate`); no stage runs it.
