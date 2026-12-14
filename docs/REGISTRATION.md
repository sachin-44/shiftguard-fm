# Project registration

**Title:** ShiftGuard-FM: Drift-Aware MLOps for Foundation-Model Visual Inspection

**Research area:** Vision with foundation models (DINOv2), MLOps

**Team size:** 1–3 (fill in names)

**Abstract**

Foundation-model embeddings make it cheap to build visual inspection classifiers, but keeping them
reliable in production is an operations problem. Drift monitors raise alarms when inputs change,
yet many changes are harmless, and retraining on every alarm wastes effort and can ship worse
models, especially when feedback labels are noisy or a new model is deployed with a fault.
ShiftGuard-FM is an end-to-end MLOps system for industrial defect inspection on six categories of the VisA dataset.
A frozen DINOv2-S/14 backbone produces image embeddings; a calibrated scikit-learn head accepts,
rejects or routes uncertain parts to human review. A controller with a fixed, readable decision
table combines four signals (embedding drift, review rate, verified accuracy from delayed labels,
and defect rate) to choose between continuing, investigating, alerting on a defect-rate change,
retraining, and rolling back. Candidates must pass a promotion gate (golden-set non-regression,
gain on recent verified data, and a feedback label-noise check), and promotions and rollbacks are
recorded in the MLflow Model Registry. We compare the controller with a static model and with
conventional drift-triggered retraining on six replayed scenarios (stable, benign lighting change,
defect-rate shift, camera defocus, contaminated feedback, and a faulty deployment), plus a
pre-registered, held-out heavy-blur scenario where retraining is needed. Controller thresholds are
chosen on separate tuning seeds and differently configured tuning scenarios, then frozen; results
are reported on five test seeds with confidence intervals, and the label-quality rule is tested
again on new seeds and contamination rates fixed in advance. We report harmful updates, unnecessary retraining, decision
errors, recall, false reject rate, review coverage, latency and recovery time. The pipeline is
reproducible with DVC, served with FastAPI, monitored with Evidently, explored in a Streamlit
console, containerised with Docker, and checked in GitHub Actions with tests and a model release
gate. DINOv2 and ResNet18 features are extracted by a GitHub Actions workflow on CPU, with an
equivalent Google Colab notebook for GPU extraction.

**Tools:** Python, scikit-learn, PyTorch (DINOv2), Google Colab, GitHub, MLflow, DVC, FastAPI,
Streamlit, Docker, GitHub Actions, Evidently AI.
