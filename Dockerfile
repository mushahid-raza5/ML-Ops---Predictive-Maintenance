# AI4I failure-prediction API: FastAPI + the exported @champion model.
#   python src/export_model.py            # writes docker/model/ from the MLflow registry
#   docker build -t ai4i-api .
#   docker run --rm -p 8000:8000 ai4i-api # http://localhost:8000/docs
FROM python:3.13-slim

# LightGBM needs the OpenMP runtime, which the slim image leaves out.
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Dependencies first, so code or model changes reuse this cached layer.
# The model's requirements pin the exact versions it was trained with; full mlflow is swapped for
# mlflow-skinny (the same loader without the server, UI and database).
COPY docker/requirements.txt requirements-serve.txt
COPY docker/model/requirements.txt requirements-model.txt
RUN grep -v '^mlflow==' requirements-model.txt > requirements-model-pinned.txt \
    && pip install --no-cache-dir -r requirements-model-pinned.txt -r requirements-serve.txt

COPY src/serve.py .
COPY docker/model ./model

ENV MODEL_DIR=/app/model \
    PYTHONUNBUFFERED=1
RUN useradd --create-home --uid 1000 api
USER api

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=3s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=2)"
CMD ["uvicorn", "serve:app", "--host", "0.0.0.0", "--port", "8000"]
