# ==============================================================================
# SkinWise AI - Training + orchestration image (PyTorch CPU, DVC, MLflow, Prefect)
# The project folder is mounted at /app at runtime (see docker-compose.prefect.yml),
# so the image only contains the environment, not the code or the data.
# ==============================================================================
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends git libgomp1 \
    && rm -rf /var/lib/apt/lists/* \
    && git config --system --add safe.directory '*'

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r /tmp/requirements.txt

WORKDIR /app
CMD ["dvc", "repro"]
