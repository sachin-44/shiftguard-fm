# Project registration

**Title:** ShiftGuard-FM: Drift-Aware MLOps for Foundation-Model Visual Inspection

**Research area:** Vision with foundation models (DINOv2), MLOps

**Team size:** 1–3 (fill in names)

**Abstract**

Foundation-model embeddings make it cheap to build visual inspection classifiers, but keeping them
reliable in production is an operations problem. Drift monitors raise alarms when inputs change,
yet many changes are harmless, and retraining on every alarm wastes effort and can ship worse
models, especially when feedback labels are noisy or a new model is deployed with a fault.
ShiftGuard-FM is an end-to-end MLOps system for industrial defect inspection on six categories of
the VisA dataset. A frozen DINOv2-S/14 backbone produces image embeddings; a calibrated
scikit-learn head accepts, rejects or routes uncertain parts to human review. A controller with a
fixed, readable decision table combines embedding drift, review rate, verified accuracy from
delayed labels and defect rate to choose between continuing, investigating, alerting, retraining
and rolling back. Candidates must pass a promotion gate (golden-set non-regression, gain on held-out
recent verified data, and a feedback label-noise check), and promotions and rollbacks are recorded
in the MLflow Model Registry. Controller thresholds are tuned on separate seeds and frozen. The
evaluation is pre-registered: ten new seeds, three shift families never seen during development
(camera shift, JPEG compression, lens dirt) plus seven replayed scenarios, one primary comparison
(harmful updates against drift-triggered retraining) and five Holm-corrected secondary comparisons
against drift-triggered retraining and against never updating, with exact paired permutation
tests and bootstrap intervals. We also report unnecessary retraining, decision errors, the
labelling budget, recall, false reject rate, review coverage and latency. The pipeline is
reproducible with DVC from a checksummed feature release, served with FastAPI, monitored with
Evidently, explored in a Streamlit console, containerised with Docker, and checked in GitHub
Actions with tests, a model release gate and a container smoke test. A Google Colab notebook
reproduces the pipeline and re-extracts DINOv2 features on a GPU to check them against the release.

**Tools:** Python, scikit-learn, PyTorch (DINOv2), Google Colab, GitHub, MLflow, DVC, FastAPI,
Streamlit, Docker, GitHub Actions, Evidently AI.
