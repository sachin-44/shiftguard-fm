# Project registration

**Title:** ShiftGuard-FM: Safe Model Updating for Foundation-Model Visual Inspection under Distribution Shift

**Research area:** Vision with foundation models (DINOv2, CLIP, SigLIP), MLOps

**Team size:** 1–3 (fill in names)

**Abstract**

Foundation-model embeddings make it cheap to build visual inspection classifiers, but keeping them
reliable in production is an operations problem. Drift monitors raise alarms when inputs change,
yet many changes are harmless, and retraining on every alarm wastes effort and can ship worse
models, especially when feedback labels are noisy or a new model is deployed with a fault.
ShiftGuard-FM is an end-to-end MLOps system for industrial defect inspection. A frozen foundation
model (DINOv2-S/14, CLIP ViT-B/16 or SigLIP ViT-B/16) produces image embeddings; a calibrated
scikit-learn head accepts, rejects or routes uncertain parts to human review. A controller with a
fixed, readable decision table combines embedding drift, review rate, verified accuracy from
delayed labels and defect rate to choose between continuing, investigating, alerting, retraining
and rolling back. Candidates must pass a four-check promotion gate (golden-set non-regression,
gain on recent verified data, a feedback label-noise check and packaged-artifact parity), and
promotions and rollbacks are recorded in the MLflow Model Registry. Controller thresholds are tuned
on separate seeds and frozen. The evaluation has five pre-registered stages, each committed before
its runs and each on new seeds, on VisA, MVTec AD 2 (real lighting changes) and KSDD2 (a different
product), against twelve baselines including the Drift Detection Method, with a priced operational
cost, exact paired tests, bootstrap intervals and Holm correction. Gated updating makes far fewer
harmful updates than drift-triggered retraining in every stage; a variant that widens human review
instead of buying labels is cheaper than never retraining on new seeds with all three backbones,
and we report where it does not win. The pipeline is reproducible with DVC from a checksummed
feature release, served with FastAPI, monitored with Evidently, explored in a Streamlit console,
containerised with Docker, and checked in GitHub Actions with tests, a model release gate, a
container smoke test and a check that every reported number matches its result file. A Google
Colab notebook reproduces the pipeline on a GPU.

**Tools:** Python, scikit-learn, PyTorch (DINOv2), open_clip (CLIP, SigLIP), Google Colab, GitHub, MLflow, DVC, FastAPI,
Streamlit, Docker, GitHub Actions, Evidently AI.
