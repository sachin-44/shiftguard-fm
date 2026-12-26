# Novelty check against the closest prior work (26 Dec 2026)

Written after an outside reader pointed out that Appendix A28 of the paper ("what is new is bounding the
recoverable error from labels on the disagreements alone") was false. Each paper below was read in full
(or, where a page was too long for one read, through every part of its text that concerns the method,
theory and limits). The false sentence is corrected in the paper, `docs/AMENDMENT_32.md` and the README.

## What is not ours

| Idea | Earlier work |
|---|---|
| Two models' errors differ only where they disagree; disagreement is visible without labels | Kääriäinen (COLT 2005); used by ease.ml/ci (Renggli et al., MLSys 2019), Sawade et al. (NeurIPS 2012), Karimi et al. (AISTATS 2021) |
| Label only the disagreements to certify a candidate against the deployed model, with anytime-valid verdicts, matching upper and lower label bounds and a sequence of promotions | DISCERN (Balachandran, arXiv 2609.17560, 2026). Its drift guarantee covers a weighted average of past risk differences, not the current regime |
| The flip set (disagreements) carries all of an update's gain; deploy only when a lower bound on the gain is positive; harm rate controlled by conformal calibration | Zheng et al. (arXiv 2612.34865, 21 Dec 2026), test-time adaptation, per batch, labels only offline |
| Query where candidates disagree and stop when no label can change the choice or the possible gain is below a label's price | PORTAL (Zhang et al., arXiv 2610.37658, 2026), per-batch choice of a test-time intervention |
| Release gates: slice-wise non-regression with incumbent fallback; scoped change; blocking false improvements | Zhang et al. (2609.13714); Usama and Qadir (2611.04192); Sunaryono (2610.29515) |
| Retrain only when the expected gain over a horizon pays a retraining cost | RAR's cost-aware binary rule (degradation × horizon ≥ cost ratio; Sadeghian et al., 2611.02251); a forecasting re-specification trigger (2606.06670, horizon × score gap × price > switch cost); CARA and UPF; RCCDA (NeurIPS 2025) |
| Deploy when the bounded saving beats a price | Textbook decision rule |

## What is still ours

1. **The decision whether an update is worth buying at all**, under drift, from a bound on the candidate's
   *gain* measured on its disagreements, with the training labels needed to build it, the probe labels,
   the price of a harmful update and the remaining horizon priced in one rule. DISCERN, the release gates
   and ease.ml/ci certify a candidate someone already built at a fixed tolerance; the flip-set paper and
   PORTAL choose per batch with no horizon or harm price; RAR's and the forecasting trigger's horizon
   rules estimate how much the *deployed* model has degraded (or a validation gap), not what the
   candidate would recover.
2. **The gap to a hindsight oracle on real long streams**: on CLEAR-10, the camera traps and Snapshot
   Serengeti, drift-, staleness- and certification-style rules recovered none or less of the oracle's
   saving; the priced rule recovered 39% to 63%.
3. The pre-registered, multi-stage evaluation with failures reported.

The statistics are not ours. A strict reviewer can call item 1 an incremental combination of known
parts; the claim stands only if the combination is shown to matter (item 2, with DISCERN- and
ease.ml/ci-style gates run as baselines) and is given a guarantee over the whole stream.

One-sentence claim: *whether to buy a model update under drift is a priced decision, and making it
from a disagreement-supported bound on the candidate's gain, with labels, harm and the remaining horizon
priced together, recovers about half of a hindsight oracle's saving on real long streams where drift-,
staleness- and certification-based rules recover none.*

Not read: arXiv 2609.32267 ("When can old evaluations certify a new model?"), whose page could not be
fetched (the fetch service's rate limit).
