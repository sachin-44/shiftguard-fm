# ShiftGuard-FM inspection service (FastAPI) and console (Streamlit) share this image.
# Base image from the Docker official-images mirror on Amazon ECR Public (same image as docker.io/python),
# because Docker Hub refused anonymous pulls from CI runners on 16-17 Dec 2026.
# CI pre-pulls the base with retries and may pass Google's Docker Hub mirror instead when ECR rate-limits (HTTP 429).
ARG BASE=public.ecr.aws/docker/library/python:3.13-slim
FROM ${BASE}
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    MLFLOW_DISABLE_TELEMETRY=true SHIFTGUARD_ROOT=/app TORCH_HOME=/app/.torch
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
# The champion uses frozen DINOv2-S/14 features, so image requests need CPU PyTorch (pinned).
COPY requirements-torch.txt .
RUN pip install --no-cache-dir -r requirements-torch.txt
COPY params.yaml .
COPY src/ src/
# Fetch the DINOv2 code and weights at build time so /predict never waits on a download
# and the container serves offline.
RUN python -c "from shiftguard.features import load_backbone; load_backbone('dinov2_vits14')"
COPY app/ app/
COPY models/ models/
COPY results/ results/
COPY reports/ reports/
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "shiftguard.api:app", "--host", "0.0.0.0", "--port", "8000"]
