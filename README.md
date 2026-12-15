# SkinWise AI

Acne severity grading from face photos, with the full MLOps cycle around the model: versioned data, reproducible training, tracking, API, orchestration, CI/CD and monitoring.

**Documentation:** [architecture](docs/architecture.md) · [deployment guide](docs/deployment.md) · [monitoring report](docs/monitoring_report.md) · API docs at http://localhost:8000/docs

The model takes a photo and predicts one of the four grades used in the ACNE04 dataset: mild, moderate, severe or very severe. It also returns a Grad-CAM heatmap that shows which areas of the face the prediction is based on.

## Results

On the test split (209 images, never used for training or for picking the best epoch):

| Model | Accuracy | Macro-F1 | ONNX size | CPU latency |
| --- | ---: | ---: | ---: | ---: |
| ResNet-18 (baseline) | 75.6 % | 0.670 | 44.7 MB | 20.5 ms |
| EfficientNet-B0 | 77.0 % | 0.729 | 16.0 MB | 10.2 ms |

Both models were trained with the same split, optimizer, number of epochs and augmentation. EfficientNet-B0 is the one served by the API.

We also tried smaller versions of the model: FP16 (8.1 MB) gives the same scores, INT8 (5.2 MB) drops to 72.7 % accuracy and 0.689 Macro-F1.

## How it is organised

- `src/`: data split, training, evaluation, ONNX export, quantization and Grad-CAM.
- `backend/`: FastAPI service that runs the ONNX model with ONNX Runtime (no PyTorch needed).
- `frontend/`: React + Vite + Tailwind interface (drag and drop, example images, webcam, Grad-CAM view).
- `notebooks/01_eda.ipynb`: exploration of the dataset.
- `report/`: LaTeX source of the report. The compiled version is `rapport_technique.pdf`.
- `flows/`: Prefect flows for ingestion, monitoring and retraining.
- `monitoring/`: Prometheus rules, Grafana dashboard, drift reference. The thresholds are in `configs/monitoring.yaml`.
- `tests/`: unit tests (data, features, model, monitoring) and integration tests of the API.
- DVC tracks the dataset and the models, MLflow tracks the training runs, GitHub Actions tests, builds and deploys.

```text
.github/workflows/   ci-tests.yml, docker-build.yml, cd.yml
configs/             monitoring.yaml
data/raw/            acne_1024.dvc (images are in DVC, not in Git)
src/                 data/, models/, monitoring/, deployment/, utils/
flows/               skinwise_flow.py
backend/             app/ (main.py, schemas.py, inference.py, monitoring.py), tests/
frontend/            src/ (App.jsx, components/, services/api.js)
tests/               unit/, integration/
monitoring/          prometheus/, grafana/, reference.csv
deploy/, scripts/    staging and prod settings, deploy.sh, smoke_test.py
docker-compose.yml   dev, plus .monitoring.yml, .prefect.yml and .deploy.yml
dvc.yaml, params.yaml
```

## Run the app

```bash
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up --build
```

Then open:

- the app: http://localhost:5173
- the API docs: http://localhost:8000/docs
- Grafana: http://localhost:3000 (admin / admin)

On Windows, `start_mlops.bat` starts this and Prefect together.

The model file `backend/app/best_model.onnx` is not stored in Git. Get it with `dvc pull`, or rebuild it with the training steps below. Without it the API still starts, but `/health` says `degraded` and `/predict` returns 503.

To run without Docker (with hot reload):

```bash
uvicorn backend.app.main:app --reload --port 8000
cd frontend && npm install && npm run dev
```

## Train and evaluate

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows (Linux/macOS: source .venv/bin/activate)
pip install -r backend/requirements.txt
pip install torch torchvision mlflow scikit-learn dvc

dvc pull                        # dataset and models
python -m src.data.dataset      # writes the train/val/test split to data/processed/
python -m src.models.train --data-dir data/raw/acne_1024 --epochs 15 --batch-size 32
python -m src.models.evaluate --onnx models/best_model.onnx --data-dir data/raw/acne_1024
```

Baseline and quantization:

```bash
python -m src.models.train_baseline --data-dir data/raw/acne_1024 --epochs 15 \
  --no-color-augmentation --onnx-path models/baseline_resnet18.onnx
python -m src.models.evaluate --onnx models/baseline_resnet18.onnx \
  --data-dir data/raw/acne_1024 --output eval_metrics_baseline.json
python -m src.models.quantize
```

5-fold cross-validation on the train and validation images (long, use a GPU). It writes `cv_metrics.json` and logs the folds to MLflow:

```bash
dvc repro --single-item cross_validate
```

The whole pipeline is also described in `dvc.yaml` (`dvc dag` to see it, `dvc repro evaluate` to retrain and evaluate, `dvc repro` to run every stage, cross-validation included). Our model was trained on a Kaggle GPU, then its outputs were recorded with `dvc commit`.

The Kaggle runs need their model files next to the database. Do this once: `python scripts/repair_mlflow_artifacts.py`. To look at the training runs:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000
```

## Orchestration (Prefect)

`flows/skinwise_flow.py` defines three flows:

- `skinwise-ingest` (every day at 02:00): `dvc pull`, adds the labelled photos found in `data/incoming/<class>/`, then checks whether the data, code or params changed.
- `skinwise-monitor` (every 6 hours): drift and production performance from the prediction logs. If something is wrong, it sends an alert and starts a retraining (at most one per week).
- `skinwise-retrain` (every Monday at 03:00): retrains only if something changed. The new model is registered in Staging, then a quality gate compares its test Macro-F1 with the previous one. Accepted: it goes to Production and the API reloads it. Rejected: it is archived and the API keeps the previous model.

A failed flow writes to `monitoring/logs/alerts.jsonl`, and to a Slack or Discord webhook if `ALERT_WEBHOOK_URL` is set.

Prefect runs in Docker (`docker-compose.prefect.yml`): `prefect-server` serves the UI and API, and `prefect-flows` serves the three scheduled deployments. It uses the training image `docker/train/Dockerfile` (PyTorch CPU, DVC, MLflow, Prefect), with the project folder mounted at `/app`.

```bash
docker compose -f docker-compose.prefect.yml up -d --build   # or double-click start_prefect.bat
# Prefect UI: http://127.0.0.1:4200
docker compose -f docker-compose.prefect.yml down            # or stop_prefect.bat
```

To retrain on demand, open Deployments, choose `weekly-retrain`, click Run, then Custom run, and set `force` to true. For a quick demo, set `epochs: 1` in `params.yaml` first (and put it back to 15 afterwards).

## API

| Method | Route | What it does |
| --- | --- | --- |
| GET | `/health` | Server status, whether the model is loaded, GPU availability |
| GET | `/model/metadata` | Architecture, input shape and class names |
| POST | `/predict` | Takes a JPEG/PNG image, returns the grade, the probabilities and the latency |
| POST | `/feedback` | Takes a `prediction_id` and the true grade, used to measure the model in production |
| GET | `/metrics` | Prometheus metrics |
| POST | `/predict/visualize` | Takes a JPEG/PNG image, returns the Grad-CAM overlay as a PNG |

```bash
curl -X POST http://localhost:8000/predict -F "file=@photo.jpg"
```

A file that is not a valid image gets a 400, and a request sent before the model is loaded gets a 503.

## Tests

Same checks as the CI:

```bash
pip install -r docker/train/requirements.txt torch torchvision pytest httpx flake8
flake8 backend src flows scripts tests
pytest

cd frontend
npm run lint
npm run build
```

## Dataset

ACNE04 (Wu et al., ICCV 2019), 1,378 face images graded on the Hayashi scale: https://github.com/xpwu95/LDL

This is a student project, not a medical tool.
