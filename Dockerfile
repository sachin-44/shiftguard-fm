# ShiftGuard-FM inspection service (FastAPI) and console (Streamlit) share this image.
FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PYTHONPATH=/app/src \
    MLFLOW_DISABLE_TELEMETRY=true SHIFTGUARD_ROOT=/app
WORKDIR /app
COPY requirements-serve.txt .
RUN pip install --no-cache-dir -r requirements-serve.txt
# The champion uses frozen DINOv2-S/14 features, so image requests need CPU PyTorch.
# The backbone code and weights are fetched by torch.hub on the first /predict call.
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu torch torchvision
COPY params.yaml .
COPY src/ src/
COPY app/ app/
COPY models/ models/
COPY results/ results/
COPY reports/ reports/
RUN useradd -m app && chown -R app /app
USER app
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request;urllib.request.urlopen('http://localhost:8000/health')" || exit 1
CMD ["uvicorn", "shiftguard.api:app", "--host", "0.0.0.0", "--port", "8000"]
