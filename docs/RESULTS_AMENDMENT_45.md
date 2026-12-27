# Results of Amendment 45: check the period you will serve

Declared in docs/AMENDMENT_45.md before any run. Analysis: `buy_check.analyse45()`,
results/amendment45/analysis.json. 460 jobs on fresh seeds (inspection worlds 5 seeds x 10 categories,
census 10 seeds x 3 targets, arXiv 5 seeds x 10 categories, each at lag 0 and lag 1).

**Verdict: 6 of 8 predictions held; the amendment is not supported as declared** (the declared failure
rule is any prediction not holding).

| prediction | mean lag 0 minus lag 1 | units where lag 0 dearer | Holm p | held |
|---|---|---|---|---|
| M2AD lighting, rule cheaper at lag 0 | -1,793 | 15 of 50 | 0.017 | yes |
| M2AD lighting, DISCERN cheaper at lag 0 | -3,448 | 7 of 50 | <0.001 | yes |
| M2AD views, rule cheaper at lag 0 | -1,306 | 20 of 50 | 0.007 | yes |
| M2AD views, DISCERN cheaper at lag 0 | -3,509 | 6 of 50 | <0.001 | yes |
| Real-IAD new categories, rule cheaper at lag 0 | -423 | 18 of 50 | 0.011 | yes |
| Real-IAD new categories, DISCERN cheaper at lag 0 | -595 | 13 of 50 | <0.001 | yes |
| Census, rule at lag 0 at most 2% dearer | +30 (+1.1%) | 18 of 30 | 0.45 | no (not shown) |
| arXiv, rule at lag 0 at most 2% dearer | +16 (+1.0%) | 28 of 50 | 0.45 | no (not shown) |

On census and arXiv the mean lies inside the 2% margin, but the test could not show it.

## Mean cost per stream

"rule" is Amendment 43's chosen rule (strat_k16); DISCERN and ease.ml/ci are the price-aware versions of
Amendment 41. Harmful = updates per stream that cut balanced accuracy by more than 1 point.

| world | lag | streams | never update | always update | rule | DISCERN | ease.ml/ci | hindsight oracle | rule harmful | DISCERN harmful | rule labels | DISCERN labels |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M2AD lighting | 1 | 200 | 22,607 | 22,169 | 19,450 | 17,837 | 17,824 | 14,491 | 0.20 | 0.75 | 231 | 1,393 |
| M2AD lighting | 0 | 200 | 22,612 | 17,440 | 17,657 | 14,390 | 14,394 | 12,775 | 0.12 | 0.35 | 258 | 1,371 |
| M2AD views | 1 | 200 | 29,422 | 25,947 | 25,755 | 23,705 | 23,378 | 18,605 | 0.38 | 1.04 | 353 | 1,606 |
| M2AD views | 0 | 200 | 29,418 | 21,772 | 24,449 | 20,196 | 20,482 | 16,466 | 0.11 | 0.52 | 334 | 1,584 |
| Real-IAD new | 1 | 200 | 6,716 | 8,592 | 5,879 | 5,870 | 6,098 | 5,305 | 0.21 | 0.18 | 294 | 596 |
| Real-IAD new | 0 | 200 | 6,718 | 5,914 | 5,457 | 5,274 | 5,221 | 4,904 | 0.08 | 0.11 | 287 | 583 |
| Census | 1 | 120 | 3,057 | 3,214 | 2,774 | 2,747 | 3,128 | 2,625 | 0.11 | 0.18 | 644 | 1,089 |
| Census | 0 | 120 | 3,057 | 3,228 | 2,804 | 2,731 | 3,086 | 2,579 | 0.09 | 0.18 | 640 | 1,091 |
| arXiv | 1 | 200 | 1,853 | 2,715 | 1,530 | 1,542 | 1,967 | 1,408 | 0.25 | 0.51 | 415 | 1,243 |
| arXiv | 0 | 200 | 1,853 | 2,582 | 1,545 | 1,511 | 1,925 | 1,386 | 0.26 | 0.61 | 376 | 1,222 |

## What it means

1. On the inspection worlds, buying labels on the period about to be served lowers cost for every
   policy: the rule by 5% to 9%, price-aware DISCERN by 10% to 19%, and harmful updates per stream fall by
   40% to 71% for the rule and 42% to 53% for DISCERN.
2. Most of the gain comes from fresher training data, not from the check itself. Updating every period
   with no check gains as much or more at lag 0 (M2AD lighting 22,169 to 17,440, views 25,947 to
   21,772, Real-IAD 8,592 to 5,914), and the hindsight oracle also gets cheaper. A candidate trained on
   the new condition is simply better on it. This was not separated in the declaration and is stated
   here as found.
3. On year-long periods (census, arXiv) the protocol changes cost by about 1%, as expected when
   consecutive periods look alike.
4. It does not change the standing of our rule: at lag 0 price-aware DISCERN is still 3% to 19%
   cheaper on the inspection worlds, and the two tie on census and arXiv, where the rule uses a third
   to a half of DISCERN's labels.
5. Reading: when a new lighting, view or camera arrives, label a small sample of it before deciding;
   reusing the last condition's labels wastes much of what any guarded update can recover. This is a
   protocol lesson for evaluations of update gates, not a new method.

## Run note

The first 220 jobs were dispatched on the commit before the Amendment 45 code and ran the old
protocol with the old policy list; their 205 published folders were removed from the results branch and
the same items rerun on the declared code. The first arXiv items named the category wrongly and
failed; the 100 correct arXiv items were dispatched separately. No result was looked at before the
rerun.
