# Amendment 3 to the pre-registration (dated 17 December 2026, IST)

This amendment was written and committed **before** any run on the seeds, the backbone and the
policies it names. The commit that adds this file, pushed to the public repository before any
Amendment 3 job was started, is the record. The original pre-registration
([`PREREGISTRATION.md`](PREREGISTRATION.md)), Amendment 1 ([`AMENDMENT_1.md`](AMENDMENT_1.md)),
Amendment 2 ([`AMENDMENT_2.md`](AMENDMENT_2.md)) and all their results stay reported unchanged.
Nothing below is tuned on, or changed after seeing, any Amendment 3 result.

## 1. Why

Three stages found the same two things. ShiftGuard makes far fewer harmful updates than
retraining on every drift alarm, with both backbones tested. But once verified labels are priced,
never retraining (`static`) is cheaper with DINOv2, and widening human review under drift
(`unc_review`) is cheaper still. A strict reviewer would add four objections:

1. **The controller loses on the cost it was built to manage.** Can a variant that keeps the
   safety result match or beat `static` and `unc_review` on total cost?
2. **No classic drift-adaptation method is compared.** Our baselines retrain on input-drift
   alarms, on a schedule, or after a shadow trial, but none uses an established error-rate drift
   detector on the verified labels.
3. **Two backbones may be a coincidence.** Does the picture hold with a third foundation model
   trained with yet another objective?
4. **Only one real-shift dataset, and its seeds were already used.** Does the MVTec AD 2 result
   hold on fresh seeds?

## 2. What changes (code committed with this amendment)

| Change | Where |
|---|---|
| **New policy `sg_review`**: ShiftGuard (rules R1–R6, the four-check gate, rollback, frozen thresholds) with one change to rule R5. When R5 fires (input drift or high uncertainty, no confirmed accuracy drop), it **no longer buys a window of extra verified labels**. Instead, while input drift or high uncertainty is flagged, the live human-review band is widened to `review_widen` × the base review rate, exactly as in the `unc_review` baseline, and the deployed model's own band is restored when the flag clears. **No new parameter**: `review_widen` = 2.0 is the value declared for `unc_review` in v1. | `simulate.run_policy`, `params.yaml` (unchanged `baselines.review_widen`) |
| **New baselines `ddm` and `ddm_gate`**: the Drift Detection Method (Gama et al., 2004) run on the error stream of the deployed model over the verified labels as they arrive. It raises a drift alarm when p + s > p_min + 3·s_min after at least 30 labels, with the published defaults (warning 2, drift 3, 30 samples), which are not tuned. On an alarm it retrains (subject to the usual cooldown and minimum labels) and restarts. `ddm` promotes every candidate; `ddm_gate` sends the candidate through ShiftGuard's gate. | `simulate.run_policy`, `params.yaml: ddm` |
| **Third foundation-model backbone**: Google SigLIP ViT-B/16 (WebLI, sigmoid image–text loss), via `open_clip` (`ViT-B-16-SigLIP`, weights `webli`), 768-d image embedding, frozen, extracted on GitHub's CPU runners for all nine image variants. Weight checksums and library versions are recorded per job. | `features.py`, `.github/workflows/amendment3.yml` |
| **SigLIP thresholds**: chosen by the **unchanged** `tune` stage (tuning seeds 100–102, the same grid, edge rule and cost), then frozen before any confirmatory SigLIP job. DINOv2 and CLIP keep their frozen thresholds. | `tune.py --backbone`, `results/tuning_siglip/` |
| **Fresh seeds**: VisA seeds **700–709** (own split file, `splits_amendment3.csv`, same leakage audit); MVTec AD 2 seeds **510–519**. None was used before. | `data.py`, `simulate.build_world` |

The design of `sg_review` was chosen **after** seeing Amendment 2's exploratory results on seeds
600–609: ShiftGuard without R5's extra labels cost about the same as `static`, and `unc_review`
was the cheapest policy there. That is exactly why it is tested only on seeds never used before,
and why its comparison with `unc_review` is part of the declared family: if `sg_review` merely
ties `unc_review`, the gated retraining adds nothing on cost, and we will say so.

## 3. Declared comparisons

Per seed, each metric is summed over the ten-scenario suite (VisA) or the four MVTec AD 2
scenarios; differences are paired over the ten seeds; exact sign-flip test (two-sided), 95%
bootstrap interval of the mean difference. Negative favours the first policy.

**Primary** (one test, α = 0.05): operational cost, `sg_review` − `static`, DINOv2, seeds 700–709.

**Family** (eight tests, Holm-adjusted together):

| # | Backbone / data | Metric | Comparison |
|---|---|---|---|
| 1 | DINOv2, VisA | cost | `sg_review` − `unc_review` |
| 2 | DINOv2, VisA | harmful updates | `sg_review` − `drift_only` |
| 3 | DINOv2, VisA | harmful updates | `sg_review` − `shiftguard`; safety counts as **kept** only if the upper end of the 95% interval is below 0.5 per seed (the Amendment 2 margin) |
| 4 | DINOv2, VisA | cost | `sg_review` − `ddm` |
| 5 | CLIP, VisA | cost | `sg_review` − `static` |
| 6 | SigLIP, VisA | cost | `sg_review` − `static` |
| 7 | SigLIP, VisA | harmful updates | `shiftguard` − `drift_only` |
| 8 | DINOv2, MVTec AD 2 (seeds 510–519) | cost | `sg_review` − `static` |

**Replications** (unadjusted, reported as replications of earlier claims on new seeds):
harmful `shiftguard` − `drift_only` (DINOv2 and CLIP); cost `shiftguard` − `static` (DINOv2);
cost `sg_patience` − `shiftguard` (DINOv2).

**Exploratory** (unadjusted, labelled as such): every other policy and pair, the ablations, the
`ddm_gate` comparisons, and the label/review price sensitivity (0, 0.05, 0.2).

## 4. How results will be read (declared now)

- A comparison with Holm-adjusted p ≥ 0.05 is **inconclusive**: no difference is shown, and no
  equivalence is claimed.
- If the primary is inconclusive or against `sg_review`, the paper says that ShiftGuard still
  does not beat never retraining on cost with DINOv2.
- If test 1 is inconclusive, the paper says that `sg_review`'s cost advantage (if any) comes from
  widening review, not from the controller's retraining.
- Every result is reported, in the paper and in `docs/RESULTS_AMENDMENT_3.md`, whichever way it
  goes. Earlier results are not re-analysed with the new policy.

## 5. What does not change

The scenario suite, the stream, the cost function and its prices, the gate, the champion model,
every frozen threshold, the statistics code, and all earlier policies.
