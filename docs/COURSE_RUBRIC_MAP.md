# ShiftGuard-FM against the course rubric

The course screens projects on five criteria (100 marks). This page maps each criterion, and each of the
screening report's recommendations, to evidence in this repository. Scores are our own honest
estimates, written so a marker can check them; they are not marks.

## The five criteria

| Criterion (marks) | Evidence | Where | Our estimate |
|---|---|---|---|
| **Novelty and differentiation (25)** | Prices labels, human review, retrains and **harmful** updates in one declared cost; gates every update and rolls back; a model of deployment length, declared before fresh-seed tests, predicts **per deployment, from its first 24 batches**, whether retraining will pay (all 8 part means and 73 of 80 deployments inside their intervals). Closest work (UPF, ICML 2025; CARA; RAR) prices retraining but not labels, review or harm, and is not tested in foundation-model vision. Against label-free adaptation, the main alternative design: self-training was harmful in 46.7% of 240 fresh-seed cases, and evidence through the gate cut that to 2.5% (Amendment 18). A risk-tiered gate spends labels only on risky candidates, using a noise estimate from the labels a candidate already has: 42.1 less cost per seed than gating every candidate, 3.1% harmful updates against 44.2% ungated (Amendment 19); on real camera and lighting changes, refusing candidates whose labels look wrong cut harmful updates from 20.8% to 1.7%, though not updating was cheaper still, which we report (Amendment 20). A label-noise check calibrated to the shift fixed the gate blocking every real-shift update, without letting mislabelled updates through (Amendment 21). A gate with an error rate stated in advance (5%) kept it on fresh seeds (4.5% of 402 non-improving candidates promoted), though it cost more than the tuned gate (Amendment 23). | [`RELATED_WORK.md`](RELATED_WORK.md), [`RESULTS_AMENDMENT_15.md`](RESULTS_AMENDMENT_15.md), [`RESULTS_AMENDMENT_18.md`](RESULTS_AMENDMENT_18.md), [`RESULTS_AMENDMENT_19.md`](RESULTS_AMENDMENT_19.md), [`RESULTS_AMENDMENT_20.md`](RESULTS_AMENDMENT_20.md), [`RESULTS_AMENDMENT_21.md`](RESULTS_AMENDMENT_21.md), [`RESULTS_AMENDMENT_23.md`](RESULTS_AMENDMENT_23.md) | 23/25: the individual parts (drift tests, reject rule, gate) are known; the combination, the tested cost model, the measured case against label-free adaptation and a gate that prices its own checks are new |
| **Problem significance and clarity (20)** | One testable question: after a shift on an inspection line, should we review, buy labels, retrain, promote or roll back, and when does each pay? | [`PROPOSAL.md`](PROPOSAL.md) | 18/20: most shifts are simulated; the real-shift sets are not time-ordered production streams |
| **Technical depth (20)** | Three frozen foundation models (DINOv2, CLIP, SigLIP); five datasets incl. Real-IAD (151,050 images) and M2AD (119,760); frozen refit against LoRA, full fine-tuning and CLIP zero-shot prompting with compute and inference cost (Amendments 16, 17); full MLOps stack. The frozen-head refit beat default-recipe LoRA, full fine-tuning and prompting; with tuned recipes LoRA gained 0.026 balanced accuracy over it (not significant after correction) at 694 times the compute, which we report against ourselves | [`RESULTS_AMENDMENT_16.md`](RESULTS_AMENDMENT_16.md), [`RESULTS_AMENDMENT_17.md`](RESULTS_AMENDMENT_17.md) | 19/20 |
| **Feasibility and scope (20)** | Built and running: DVC pipeline, MLflow registry, FastAPI, Streamlit, Docker, CI, one-command lifecycle demo; every experiment ran on free CPU runners | `make repro`, `make lifecycle`, `make verify` | 20/20 |
| **Evaluation and research potential (15)** | Twelve baselines incl. DDM; every claim declared before its fresh-seed run (23 stages, one of them not supported and reported as such); Holm-corrected tests; every number in the paper checked against result files in CI; unfavourable results kept | [`EVALUATOR_REPORT.md`](EVALUATOR_REPORT.md), [`claims.yaml`](claims.yaml) | 15/15 |
| **Total** | | | **about 95/100** |

## The report's recommendations

| Recommendation | Status | Where |
|---|---|---|
| For this project: define the safe-update policy, shift detector, rollback mechanism and safety constraints | Done: decision table, K-S and nearest-neighbour drift tests, four-check gate with artifact parity, automatic rollback | [`PROPOSAL.md`](PROPOSAL.md) section 4; paper section 3 |
| For this project: a measurable industrial inspection dataset | Done: VisA, KSDD2, MVTec AD 2, Real-IAD, M2AD | [`PROPOSAL.md`](PROPOSAL.md) section 5 |
| For this project: comparison with static and fine-tuning baselines | Done: static head, refit, LoRA, full fine-tuning, zero-shot prompting, with compute; fine-tuning recipes re-chosen on practice seeds and tested again | [`RESULTS_AMENDMENT_16.md`](RESULTS_AMENDMENT_16.md), [`RESULTS_AMENDMENT_17.md`](RESULTS_AMENDMENT_17.md) |
| 1. A 1–2 page proposal | Done | [`PROPOSAL.md`](PROPOSAL.md) |
| 2. Related-work table of 8–12 papers with the closest two systems and a differentiation row | Done: 14 works; closest UPF and CARA, closest system RAR | [`RELATED_WORK.md`](RELATED_WORK.md) |
| 3. Measurable baselines | Done: twelve policy baselines and four adaptation baselines | paper Tables 2–5, 15 |
| 4. Prompting, parameter-efficient and frozen-feature baselines with compute and inference cost | Done | [`RESULTS_AMENDMENT_16.md`](RESULTS_AMENDMENT_16.md) |
| 5. Full lifecycle: monitoring, drift detection, adapt decision, validation, deployment, rollback, audit logs | Done: `make lifecycle` replays two streams (one promotion later rolled back, one candidate blocked) and writes a hash-chained audit log; editing any record is detected | `src/shiftguard/lifecycle.py`, `results/lifecycle/` |
