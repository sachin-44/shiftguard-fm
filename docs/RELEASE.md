# Which model ships, and why

**Decision (16 December 2026):** the model in `models/champion.joblib`, served by the API and
checked by CI, is the initial champion of seed 300, rebuilt with the Amendment 1 golden-gate split.
It is *not* the champion of the Amendment 1 registry replay (seed 400).

## What happened

1. Amendment 1 (section 7) fixed in advance which seed the MLflow registry replay uses: the first
   confirmatory seed on which ShiftGuard both promotes and rolls back in `failed_update`, else the
   first with a promotion, else the first seed. No seed in 400–409 had a promotion, so the replay
   ran on seed 400 and its champion stayed the initial model (v1).
2. CI's release gate (`python -m shiftguard.release_gate`, thresholds in `params.yaml:
   release_gate`) then failed on that model: recall 0.762 on its golden-gate set, under the 0.80
   floor. AUROC 0.946, balanced accuracy 0.852 and calibration error 0.018 passed.
3. We did not lower the threshold and did not change the demo seed. Instead we added a release
   rule to `registry.py`: the registry champion ships only if it passes the release gate; if it
   fails, the previous release stays in service. The previous release is the initial champion of
   the v1 registry seed (300, `params.yaml: release.previous_release_seed`), rebuilt with today's
   code so its golden set is also the Amendment 1 golden-gate half. On that set it passes: recall
   0.857, AUROC 0.975, balanced accuracy 0.901, calibration error 0.031.

## Why this is post hoc, and what it does not change

The rule was written after we saw the seed-400 model fail, so it is a post-hoc engineering
decision, not part of either pre-registration. It changes only which artifact is packaged and
served. No experiment, threshold, seed or reported number depends on it: every replay result in
`docs/RESULTS.md` comes from `results/stream`, `results/external` and `results/loco`, which the
release rule does not touch.

It is also what a release gate is for. A model that misses the release floor should not replace
the one in service; the seed-400 result is a small, honest example of the gate blocking a release.

## Where to check

- `results/release.json`: the rule, both gate results (pass and fail) and the decision.
- `results/release_provenance.json`: the commit and GitHub Actions run that rebuilt the artifacts
  (`experiments` workflow, stage `registry`).
- `results/registry_log.json`: the registry replay on seed 400.
