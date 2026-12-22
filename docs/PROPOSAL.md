# Project proposal: ShiftGuard-FM

**ShiftGuard-FM: Safe Model Updating for Foundation-Model Visual Inspection under Distribution Shift**

Foundation Models course project, MTech in Artificial Intelligence. Code and results:
github.com/sachin-44/shiftguard-fm. All numbers below are checked against the result files by
`make verify`.

## 1. Problem

A visual inspection line uses a classifier on frozen foundation-model features to accept or reject
parts. The camera, lighting or lens changes; accuracy drops. Retraining on every drift alarm is the
default MLOps answer, but it costs labels, and a retrained model can be **worse** than the one it
replaces (a harmful update) when labels are few, late or noisy. The operator has to decide, batch by
batch: keep the model, send uncertain parts to a person, buy labels, retrain, promote, or roll back.

## 2. Research gap

Work on *when to retrain* (Žliobaitė et al. 2015; CARA, Mahadevan and Mathioudakis 2023; UPF, Regol et
al. ICML 2025) trades retraining cost against staleness and assumes a paid-for retrain helps. Work on
*safe updates* (Bansal et al. 2019; Yan et al. CVPR 2021) reduces regressions in how a model is
trained, not whether it should be deployed. Label-free test-time adaptation (Tent, ICLR 2021) can drift
silently on long streams (RDumb, NeurIPS 2023); on our data label-free self-training was harmful in 46.7%
of 240 fresh-seed cases (Amendment 18). No prior work we found prices labels, human review,
retrains and harmful updates together for foundation-model visual inspection and tests, before running
it, when retraining will pay. See [`RELATED_WORK.md`](RELATED_WORK.md) (14 works).

## 3. Objectives

1. A controller that monitors drift on frozen embeddings, decides among review, investigation, retrain
   and rollback, and promotes a candidate only through a gate that spends labels only on risky
   candidates (O1). Result: 42.1 less cost per seed than gating every candidate, 3.1% harmful updates
   against 44.2% ungated (Amendment 19); on real shifts, 1.7% against 20.8% (Amendment 20).
2. A declared operational cost (errors, labels, review, unnecessary retrains, harmful updates) and a
   price-set reject rule for human review (O2).
3. A model of deployment length that predicts, per deployment and from its first 24 batches, whether
   retraining will pay, tested on fresh seeds (O3).
4. A measured answer to *how* to adapt: frozen-head refit against LoRA, full fine-tuning and zero-shot
   prompting, with compute and inference cost (O4). Result: the refit recovers most of what a shift costs;
   tuned LoRA adds 0.026 balanced accuracy at 694 times the training compute.
5. A complete, reproducible MLOps lifecycle: DVC pipeline, MLflow registry, FastAPI service, Streamlit
   console, Evidently monitoring, Docker, CI release gate, rollback and a tamper-evident audit log (O5).

## 4. Architecture

Image → frozen backbone (DINOv2-S/14; CLIP and SigLIP ViT-B/16 as checks) → calibrated logistic head →
decision with a reject option (Chow's rule, threshold from the declared prices) → per-batch monitor
(K-S on PCA embeddings, nearest-neighbour drift test, live error from verified labels) → controller
rules (review, investigate, retrain on cost evidence, roll back) → candidate gate (held-out gain, golden
set, feedback noise, artifact parity) → MLflow registry promotion → rollback on post-deployment
degradation. Every step is written to a hash-chained audit log (`make lifecycle`).

## 5. Datasets

VisA (6 categories, 4,709 images, synthetic and physical shifts), KSDD2 (real surface defects), MVTec
AD 2 (real lighting changes), Real-IAD (151,050 images, real camera positions; gated, used under its
licence), M2AD (119,760 images, real view and illumination changes). Splits are seeded and
leakage-audited (no exact or near-duplicate image crosses a split).

## 6. Baselines

Twelve baselines, including never retrain, retrain on every drift alarm, periodic retraining, the Drift
Detection Method (DDM), label-budget-matched versions, the price-set reject rule with and without bought
labels; for adaptation depth: frozen head without adaptation, LoRA (rank 8), full fine-tuning and CLIP
zero-shot prompting.

## 7. Metrics

Declared operational cost per run; harmful and unnecessary updates; balanced accuracy, recall and false
reject rate; review rate; prediction-interval coverage and rank correlation for the cost model; training
compute (CPU seconds), inference time per image and registry artifact size for each adaptation method.
Every test is two-sided with Holm correction and declared before its fresh-seed run.

## 8. Timeline (as carried out)

| Week | Work |
|---|---|
| 1 (14–15 Dec) | Pipeline, controller, registry, API, console, Docker, CI; first pre-registered run on VisA |
| 2 (16–18 Dec) | Real shifts (KSDD2, MVTec AD 2, Real-IAD, M2AD); fixed drift test; independent Colab reproduction |
| 3 (19–21 Dec) | Price-set review rule; cost model of when retraining pays (Amendments 10–15); adaptation comparison (16); lifecycle audit log |
| Remaining | Final report and presentation; optional real production stream if one becomes available |

## 9. Deliverables

Public repository with code, 21 pre-registrations and their results; ICLR-format paper and a plain
technical report; one-command reproduction (`make repro`, `make verify`, `make lifecycle`); Docker image
serving the model; Streamlit operator console; evaluator report and a reviewer-objections log.

## 10. Limitations stated up front

The shifts on VisA and KSDD2 are simulated; the real-shift datasets are not time-ordered production
streams; label and review prices are declared, not measured on a line. Under these prices, buying
labels has not paid against reviewing without labels on any dataset.
