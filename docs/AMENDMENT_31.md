# Amendment 31: the closest operational methods, run on the same long streams

Declared on 25 Dec 2026 (IST), after practice runs only and before any test run of these baselines.
Every earlier result is kept as reported. Free GitHub CPU runners only; no new data.

## Why

An outside review (25 Dec 2026) found that RAR, UPF and CARA are discussed but never run, and that
reject-all and an ordinary statistical release gate were missing. This round runs them on the two long
real streams against Amendment 29's cost-aware ShiftGuard rule (`cost_gate`).

## Design (frozen from here; `src/shiftguard/clearstream.py` `_baseline_decide`, `src/shiftguard/baselines_check.py`)

Same streams, labels, holdout and prices as Amendments 29 (CLEAR-10, DINOv2) and 30 (camera traps). The
test classes and seeds are those of Amendments 29 and 30 (3100-3109 and 3200-3209): these baselines have
never been run on them, but the streams and ShiftGuard's results on them are already known, so this is a
re-use of seeds, not a fresh-seed test. Each baseline is adapted to priced labels; how faithful each is:

- **Reject every candidate:** the gated policies' candidate and 320 labels each period, never deployed.
- **Plain statistical release gate:** the same candidate and labels; promote iff an exact one-sided
  binomial test on the holdout's discordant pairs gives p < 0.05. No golden set, no noise check.
- **RAR** (arXiv 2611.02251): gate 1, the same nearest-neighbour drift test; gate 2, label availability,
  here by buying the period's 200 labels; gate 3, accuracy on them at least 0.05 below the deployed
  model's calibration accuracy; then a canary on 120 bought holdout labels: no worse than the incumbent's
  accuracy minus 0.03, and discordant-pair z at least 1 (the paper's default). Traffic splitting,
  corruption holds and alert costs have no counterpart here.
- **CARA-CT** (arXiv 2310.04216): needs a labelled batch every period, so it buys the 200 labels every
  period; relative staleness is the RBF-weighted error on the new labels near 200 unlabelled images of
  the period, minus the same on the data the deployed model was trained on; it deploys the refit when
  the accumulated staleness reaches tau. The paper tunes tau offline; here tau = 2.0, the grid value
  (0 to 8) with the lowest mean cost on practice data. The paper assumes free labels, so buying them
  every period is the main departure, and it makes CARA expensive here.
- **UPF** (Regol et al., ICML 2025): also buys the labels every period, records each trained model's
  error on later labels, fits ElasticNetCV on [i, j, j - i, mean shift] and deploys the refit iff its
  forecast error is lower than the deployed model's. With the paper's constant variance the 95%
  quantiles compare as the means; the declared prices give retraining itself no cost, so alpha = 0.

Practice data (labels baseball, bus, camera for CLEAR-10 and aepyceros melampus, bos taurus, empty for
camera traps; seeds 100-102; `results/amendment31/design.json`), mean cost per stream:

| Policy | CLEAR-10 | Camera traps |
|---|---|---|
| ShiftGuard, cost-aware | 162.7 | 1042.7 |
| Never update | 162.7 | 1060.8 |
| RAR | 181.1 | 992.0 |
| Plain statistical release gate | 418.7 | 985.6 |
| Reject every candidate | 418.7 | 1188.8 |
| CARA-CT (tau 2.0) | 784.3 | 1592.7 |
| UPF | 1045.5 | 1539.7 |

## Declared predictions (family ZE; unit: the seed, 10 seeds, each the mean over the seven test labels and four conditions; Wilcoxon, two-sided, Holm over 9)

CLEAR-10, cost per stream, ShiftGuard cost-aware minus: 1. RAR **lower**; 2. the statistical gate
**lower**; 3. CARA-CT **lower**; 4. UPF **lower**.
Camera traps, cost per stream, ShiftGuard cost-aware minus: 5. RAR **higher** (against us);
6. the statistical gate **higher** (against us); 7. CARA-CT **lower**; 8. UPF **lower**.
Camera traps, harmful updates per stream: 9. ShiftGuard cost-aware minus RAR **lower**.

**Supported** if all nine come out as predicted with Holm p < 0.05.

## What would count against us, disclosed now

- On camera traps, where errors do rise, RAR and a plain statistical gate were cheaper than ShiftGuard
  in practice, so we predict that ShiftGuard loses to both there.
- CARA and UPF lose mainly because they buy labels every period; with free labels, as in their papers,
  they might not lose.
- The seeds and labels are re-used from Amendments 29 and 30.
