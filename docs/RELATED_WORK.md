# Related work and how ShiftGuard-FM differs

Fourteen works closest to ShiftGuard-FM, checked against their published versions on 21 Dec 2026. The
two closest decision methods are UPF and CARA; the closest system is RAR. The last two rows state what
ShiftGuard-FM adds.

Columns: **Decides** what the method chooses; **Prices labels/review** whether the cost of buying
labels or human review enters the decision; **Guards against harmful updates** whether a bad update
is caught before or after deployment (gate, rollback); **FM vision** whether it is evaluated on frozen
foundation-model features for visual inspection; **Pre-registered** whether claims were declared
before fresh-seed tests.

| # | Work | Decides | Prices labels/review | Guards against harmful updates | FM vision | Pre-registered |
|---|---|---|---|---|---|---|
| 1 | Gama et al., *Learning with Drift Detection* (DDM), SBIA 2004 | retrain when the labelled error rate rises | no | no | no | no |
| 2 | Rabanser, Günnemann, Lipton, *Failing Loudly*, NeurIPS 2019 | whether a shift happened (two-sample tests on embeddings) | no | no (detection only) | partly (CNN features) | no |
| 3 | Žliobaitė, Budka, Stahl, *Towards Cost-Sensitive Adaptation: When Is It Worth Updating Your Predictive Model?*, Neurocomputing 2015 | whether an update is worth its cost | update cost, not label cost | no | no | no |
| 4 | Mahadevan, Mathioudakis, *Cost-Effective Retraining of Machine Learning Models* (CARA), arXiv 2023 | retrain or keep, trading staleness against retraining cost | retraining cost | no | no | no |
| 5 | Regol, Schwinn, Sprague, Coates, Markovich, *When to Retrain a Machine Learning Model* (UPF), ICML 2025 | when to retrain, forecasting error under shift with uncertainty | retraining cost | no | no | no |
| 6 | Sadeghian et al., *Retrain, Alert, or Rollback?*, arXiv 2026 | retrain, alert or roll back (state machine, canary promotion) | no | yes (rollback) | no (tabular) | no |
| 7 | Bansal et al., *Updates in Human-AI Teams*, AAAI 2019 | how to update without breaking users' expectations | no | partly (compatibility loss) | no | no |
| 8 | Yan et al., *Positive-Congruent Training*, CVPR 2021 | how to train an update with fewer new errors | no | partly (fewer regressions) | no | no |
| 9 | Chow, *On Optimum Recognition Error and Reject Tradeoff*, IEEE Trans. IT 1970 | when to send an item to a person | yes (reject cost) | no | no | no |
| 10 | Wang et al., *Tent: Fully Test-Time Adaptation by Entropy Minimization*, ICLR 2021 | how to adapt without labels | no labels used | no | no | no |
| 11 | Press et al., *RDumb*, NeurIPS 2023 | shows label-free continual adaptation can collapse on long streams; periodic reset helps | no labels used | reset to the original model | no | no |
| 12 | Hu et al., *LoRA: Low-Rank Adaptation of Large Language Models*, ICLR 2022 | parameter-efficient fine-tuning | no | no | applies to ViTs | no |
| 13 | Jeong et al., *WinCLIP: Zero-/Few-Shot Anomaly Classification and Segmentation*, CVPR 2023 | anomaly detection by prompting CLIP, no training | no | no | yes (fixed model) | no |
| 14 | Ravi et al., *SAM 2: Segment Anything in Images and Videos*, arXiv 2024 / ICLR 2025 | promptable segmentation foundation model | no | no | yes (fixed model) | no |
| | **ShiftGuard-FM (ours)** | when to review, investigate, retrain, promote and roll back a frozen-FM head | **yes: labels, review, retrains and harmful updates in one declared cost** | **yes: four-check gate, artifact check, automatic rollback, audit log** | **yes: DINOv2, CLIP, SigLIP on VisA, KSDD2, MVTec AD 2, Real-IAD, M2AD** | **yes: 38 stages, fresh seeds** |
| | **How we differ** | UPF, CARA and Žliobaitė et al. treat a retrain as beneficial once paid for. We count **harmful** updates, price the labels and human review needed to catch them, and show with a tested model (Amendments 12 to 15) when retraining pays at all; a deployment's own first 24 batches predict its saving (73 of 80 inside their intervals). RAR has rollback but no label or review pricing and no vision setting. Label-free adaptation (Tent, and SAM 2-style selective adaptation on unlabelled scenes) can drift silently (RDumb), and we measured it: label-free self-training on frozen features was harmful in 46.7% of 240 fresh-seed cases and cut defect recall from 0.719 to 0.591 (Amendment 18). ShiftGuard detects without labels but **updates only on verified labels through a gate**, which cut harmful label-free updates to 2.5%, and Amendment 16 measures whether parameter-efficient or full fine-tuning would have been worth its compute. | | | | |

## How the project differs from a label-free selective-adaptation design

A common design adapts a segmentation foundation model (for example SAM 2) on unlabelled scenes when a
label-free drift signal fires. ShiftGuard-FM differs in four ways a reader can check:

1. **Updates need evidence, and we measured why.** Without it, label-free self-training was harmful in 46.7% of 240 fresh-seed cases (Amendment 18); 120 verified images through the gate cut that to 2.5%. Gating only risky candidates (Amendment 19) cost 42.1 less per seed than gating all, with 3.1% harmful updates against 44.2% ungated; on real shifts (MVTec AD 2, M2AD, Real-IAD) refusing candidates whose labels look wrong cut harmful updates from 20.8% to 1.7%, though not updating was cheaper still (Amendment 20). A label-noise check calibrated to the shift (excess over the gate holdout's own estimate) let correct real-shift updates through while still stopping mislabelled ones (Amendment 21). Drift is detected without labels (K-S and nearest-neighbour tests on frozen
   embeddings), but no model is promoted without passing a gate on verified labels, a golden set and an
   artifact-parity check; a promoted model that underperforms is rolled back automatically.
2. **Every action has a price.** Labels, human review, unnecessary retrains and harmful updates are
   priced in one declared cost, so "adapt" competes with "review more" and "do nothing".
3. **When to adapt is predicted and tested.** The cost model (Amendments 12 to 15) was declared before
   fresh-seed tests and predicts, per deployment, whether retraining will pay.
4. **Adaptation depth is measured, not assumed.** Amendment 16 compares the frozen-head refit with LoRA,
   full fine-tuning and CLIP zero-shot prompting on the same labelled budget, with compute and inference
   cost.

Full citations are in `docs/paper/iclr/refs.bib`.

## Comparing a candidate with the deployed model from disagreement labels (added 26 Dec 2026)

Kääriäinen (COLT 2005) first used the fact that two models' errors differ only where they disagree;
ease.ml/ci (Renggli et al., MLSys 2019), active comparison (Sawade et al., NeurIPS 2012) and online
active model selection (Karimi et al., AISTATS 2021) build on it. DISCERN (Balachandran, arXiv
2609.17560) labels only disagreements and gives anytime-valid no-regression verdicts for a given
candidate, with matching label bounds. Release gates in 2026 certify slice-wise non-regression
(2609.13714), scoped change (2611.04192) or real improvement (2610.29515); for test-time adaptation the
flip-set paper (2612.34865) and PORTAL (2610.37658) choose per batch. What remains ours is set out in
[`NOVELTY_CHECK.md`](NOVELTY_CHECK.md).

## Checked 28 Dec 2026

Three newer works are close to the question of when an update is worth deploying.

- **Mondal et al., *When Can Old Evaluations Certify a New Model? Label-Efficient Release Decisions
  under Evaluator Drift*, arXiv 2609.32267 (Sept 2026).** Decides when evidence from earlier
  evaluations can still certify a new release, with labels priced, using a portfolio of monitors that
  needed 47% to 74% of the labels of a prediction-powered monitor. Closest to our served-period finding
  (Amendment 45: check on the period that will be served, not the one just past). It is not evaluated on
  time-ordered streams with a deploy-or-wait decision each period.
- **Kuboyama, *How Many Labels Does Model Choice Need?*, arXiv 2609.18622 (Sept 2026).** Label
  certificates for choosing between frozen models from one fixed pool; no drift and no horizon.
- **Choi, *Adapt to the Light, Not to the Defects: Anchored Threshold Recalibration for Visual Anomaly
  Detection*, arXiv 2612.09701 (Dec 2026).** Moves the decision threshold without labels under real
  lighting change on M2AD, the dataset we use; it does not decide whether to retrain or deploy a
  candidate, and reports no label costs.

None of the three changes our standing: the disagreement-labelling idea is DISCERN's and earlier, and
at ordinary label prices DISCERN given our prices costs less than our rule on M2AD (Amendments 41, 43
and 44). Our rule is cheaper only when a label costs about as much as three false alarms (Amendment 44).
