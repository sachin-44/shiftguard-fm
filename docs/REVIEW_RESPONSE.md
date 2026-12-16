# Response to the two external reviews

Two independent reviews were made of the v1 results: one scored the project 7.5/10 with five
numbered fixes, a second scored it 8.7/10. This file lists every point they raised, what was
changed, and where to check it. The plan for the changes was written down and committed **before**
any new run ([`AMENDMENT_1.md`](AMENDMENT_1.md), commit `f8373aa`). The v1 results stay reported
unchanged next to the new ones in [`RESULTS.md`](RESULTS.md); nothing was dropped.

The outcomes of the new runs, favourable or not, are in [`RESULTS.md`](RESULTS.md) and summarised
in the [README](../README.md#headline-results) and the technical report
([`paper/shiftguard_fm_technical_report.pdf`](paper/shiftguard_fm_technical_report.pdf)).

| Review point | What changed | Where to check |
|---|---|---|
| The cost ignored the extra verified labels ShiftGuard buys | Declared operational cost that prices each verified label and each image sent to human review (0.1 of a wrong decision), used for tuning and reporting; sensitivity at prices 0, 0.05 and 0.2 | `params.yaml: costs`, `simulate.operational_cost`, RESULTS "Sensitivity" |
| Baselines did not get the same label budget | `_m` versions of the drift, drift-plus-gate, periodic and shadow baselines whose label rate is raised to ShiftGuard's own label count on the same seed and scenario | `simulate.run_seed`, RESULTS Amendment 1 totals |
| Missing baselines | `drift_gate` (drift trigger through the same gate), `periodic` (K tuned), `shadow` (candidate runs in shadow before promotion), `unc_review` (no retraining, wider human review) | `simulate.run_policy`, RESULTS |
| No way to trade labels against errors | New rule `sg_budget`: ShiftGuard buys extra labels only when the label-free estimate of the error increase, valued over a payback horizon, is at least the price of those labels | `simulate.run_policy`, `params.yaml: budget_rule` |
| Calibration and gate used related validation data (in-sample gate) | Validation split into `val_cal` (calibration, threshold, review band) and `val_gate` (golden set, never fitted); the CI release gate and the registry fixture use `val_gate` | `simulate._split_val`, `release_gate.py`, `registry.py` |
| The gate tested the in-memory candidate, not the packaged artifact | Artifact parity check: the artifact that serving runs must agree with the tested candidate on 99% of golden-set decisions; new ablation `sg_no_artifact_check` | `controller.artifact_parity`, RESULTS failed_update ablation |
| Tuning had no shift where retraining is needed, and the optimum sat on the grid edge | `noise` added to the tuning scenarios only; grid widened to 100 settings with a declared one-time edge extension; the result reports whether the optimum is interior | `tune.py`, RESULTS "Amendment 1 controller tuning" |
| Label-noise check did not fail closed | Too few distinct images to estimate noise now counts as too noisy | `controller.noise_too_high`, `tests/test_simulate.py` |
| Stream sampled with replacement | Sampling without replacement until a pool is used up; reuse reported as `distinct_image_share` | `simulate._Cycler`, test |
| Seeds re-split the same images, so they are not independent | Leave-one-category-out analysis with the category as the unit (re-tuned without the category each time), and a second dataset; the dependence is still stated as a limitation | `loco.py`, RESULTS LOCO section |
| All shifts synthetic, one dataset | External test on MVTec AD 2, real photographs of the same objects under different lighting, with the frozen VisA thresholds | `mvtec2.py`, RESULTS external section |
| Registry demo seed showed no promotion or rollback | The demo seed is chosen by a declared rule (first confirmatory seed where ShiftGuard both promotes and rolls back on `failed_update`). Outcome: no seed in 400–409 had a promotion, so the rule fell back to seed 400 and the demo again shows one version. That model then failed the release gate (recall 0.762 < 0.80); a post-hoc release rule keeps the previous release in service | `registry.demo_seed`, `results/registry_log.json`, `results/release.json`, [`RELEASE.md`](RELEASE.md) |
| Evidently agreed with the controller by construction | Evidently is now called a consistency check; an independent drift check (domain classifier on the full 768-d embedding, cross-validated AUC) is added | `monitoring.domain_auc`, RESULTS drift section |
| A token was needed to run the project | The repository and feature releases are public; no token or secret is needed | README "Reproduce", Colab notebook |
| Pre-registration could be edited after the fact | Plans pinned by commit hash and date before the runs (tags could not be created from this environment) | `AMENDMENT_1.md` section 9 |

## What the new runs found

- **Confirmed again:** fewer harmful updates than retraining on every alarm (fresh seeds −6.1 per
  seed, 10/10, p 0.002; MVTec AD 2 −4.3, Holm p 0.006).
- **New, and unfavourable:** with labels priced, ShiftGuard costs more than never retraining
  (+150.0, Holm p 0.018; MVTec AD 2 +43.5) and more than widening human review (+172.1). sg_budget
  cuts ShiftGuard's cost by 111 but still costs 38.7 more than static.
- **New, and favourable:** with the same labels, ShiftGuard costs less than periodic retraining
  (−109.2, Holm p 0.018).
- **Could not be confirmed by design:** the LOCO analysis (smallest attainable Holm p 0.094).
- **Exploratory explanation** (`scripts/diagnostics.py`): almost all of the extra cost is
  investigation labels that rarely lead to an update.

## What could not be fixed

- There is still no real chronological production stream. Verified labels are replayed ground
  truth, the contaminated feed and the faulty deployment are injected, and the VisA shifts are
  synthetic. MVTec AD 2 adds real lighting changes, but its photographs are not time-ordered.
- On MVTec AD 2 the starting model is weak (balanced accuracy about 0.58), because labelled
  defects exist only in its public test set, and stream images repeat.
