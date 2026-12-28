# Results of Amendment 48: a second head type

Declared in docs/AMENDMENT_48.md (commit 6f1f5fc0) before any run. 150 runs (three worlds, ten
categories, five fresh seeds each; 200 streams per world), workflow runs 52251107006 and 52254303694,
analysis `python -m shiftguard.buy_check analyse48` (results/amendment48/analysis.json).

**Verdict: not supported, 4 of 6 predictions held.**

| prediction | mean difference per unit | units a dearer | Holm p | held |
|---|---|---|---|---|
| M2AD lighting: rule cheaper than never updating | -3,387.7 | 20 of 50 | 0.0003 | yes |
| M2AD views: rule cheaper than never updating | -5,088.7 | 11 of 50 | <0.001 | yes |
| Real-IAD: rule cheaper than never updating | -1,289.5 | 28 of 50 | 0.22 | **no** |
| M2AD lighting: DISCERN cheaper than the rule | -3,086.2 | 7 of 50 | <0.001 | yes |
| M2AD views: DISCERN cheaper than the rule | -177.7 | 23 of 50 | 0.53 | **no** |
| Real-IAD: rule at most 2% dearer than DISCERN | -244.2 | 16 of 50 | 0.029 | yes |

**Not tested, reported beside the tests** (mean cost per stream; share of the oracle's saving over
never updating; harmful updates per stream):

| world | never | update always | rule | DISCERN, priced | old gate | oracle |
|---|---|---|---|---|---|---|
| M2AD lighting | 24,911 | 22,325 | 21,523 (34%, 0.25) | 18,437 (65%, 0.70) | 24,873 (0%, 0.06) | 14,952 |
| M2AD views | 30,099 | 27,950 | 25,010 (47%, 0.43) | 24,832 (49%, 1.01) | 28,557 (14%, 0.19) | 19,340 |
| Real-IAD | 7,796 | 8,418 | 6,506 (61%, 0.24) | 6,750 (49%, 0.21) | 7,675 (6%, 0.05) | 5,668 |

**What it means.** With a one-hidden-layer head the picture is close to logistic regression's
(Amendment 45, other seeds): the rule saves money over never updating on average on all three worlds
(13.6%, 16.9%, 16.5%), but on Real-IAD the saving is uneven (the rule was dearer on 28 of 50 units) and
the test could not show it. Price-aware DISCERN still costs less on M2AD lighting; on M2AD views the two
now tie, and on Real-IAD the rule is cheaper than DISCERN (61% against 49% of the oracle's saving).
DISCERN deployed more and made about two to three times as many harmful updates per stream on M2AD, with
four times as many labels. The ranking is therefore not an artefact of a linear head, and the head
type shifts the margin between the rule and DISCERN on two of the three worlds.
