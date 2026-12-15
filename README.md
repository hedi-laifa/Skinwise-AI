# SkinWise AI

Acne severity grading from a face photo: mild, moderate, severe or very severe ([ACNE04](https://github.com/xpwu95/LDL) dataset). A Grad-CAM heatmap shows the areas of the face behind each prediction.

The project covers the whole cycle: versioned data, reproducible training, tracking, API, web interface, orchestration, CI/CD and monitoring. It was made for two modules: Advanced Deep Learning (axis 1, CNN and transfer learning) and MLOps.

## Run it

You need Docker Desktop.

**On Windows**, double-click `START_SKINWISE.bat`. It starts everything, opens the pages, and shows a menu for the demo and to stop.

**With commands:**

```bash
docker-compose up --build                        # the application
docker compose --profile mlops up -d --build     # the application + monitoring, MLflow and Prefect
```

| Page | Address |
|---|---|
| Application | http://localhost:5173 |
| API docs (Swagger) | http://localhost:8000/docs |
| Grafana dashboard | http://localhost:3000/d/skinwise |
| Prometheus alerts | http://localhost:9090/alerts |
| MLflow | http://localhost:5000 |
| Prefect | http://localhost:4200 |

The weights are never in Git. `START_SKINWISE.bat` downloads the model if it is missing. With commands, do it once before the first start:

```bash
curl -fL https://github.com/hedi-laifa/Skinwise-AI/releases/download/model/best_model.onnx -o backend/app/best_model.onnx
```

## Results

On 209 test photos, never used for training or to choose the best epoch:

| Model | Accuracy | Macro-F1 | ONNX size | CPU latency |
|---|---:|---:|---:|---:|
| ResNet-18 (baseline) | 75.6 % | 0.670 | 44.7 MB | 20.5 ms |
| **EfficientNet-B0** (served) | **77.0 %** | **0.729** | 16.0 MB | 10.2 ms |
| EfficientNet-B0, FP16 | 77.0 % | 0.729 | 8.1 MB | 10.5 ms |
| EfficientNet-B0, INT8 | 72.7 % | 0.689 | 5.2 MB | 11.9 ms |

## Project structure

```text
backend/             FastAPI + ONNX Runtime API, and its tests
frontend/            React + Tailwind interface (upload, examples, webcam, Grad-CAM)
src/                 data/, models/, monitoring/, utils/ : training, evaluation, drift detection
flows/               Prefect flows: ingestion, monitoring, retraining
tests/               unit/ (data, features, model, drift) and integration/ (API with a real model)
data/  models/       photos and weights, versioned with DVC, never in Git
metrics/             scores written by the DVC pipeline
configs/             monitoring and quality thresholds
monitoring/          Prometheus rules, Grafana dashboard, drift reference
deploy/              staging and prod: deploy.sh, smoke_test.py, settings
notebooks/           01_eda.ipynb, exploration of the dataset
docs/                architecture, deployment guide, monitoring report
report/              LaTeX source of rapport_technique.pdf
docker-compose.yml   all the services         dvc.yaml, params.yaml   training pipeline
```

More details: [architecture](docs/architecture.md) · [deployment guide](docs/deployment.md) · [monitoring report](docs/monitoring_report.md)

## API

| Method | Route | What it does |
|---|---|---|
| GET | `/health` | Server, GPU and loaded model version |
| GET | `/model/metadata` | Name, architecture, scores and classes of the model |
| POST | `/predict` | JPEG/PNG photo → grade, probabilities, latency |
| POST | `/predict/visualize` | JPEG/PNG photo → Grad-CAM overlay (PNG) |
| POST | `/feedback` | True grade of an earlier prediction, to measure the model in production |
| GET | `/metrics` | Prometheus metrics |

An invalid image gets a 400. A request sent before the model is loaded gets a 503.

## Training

With Python 3.11:

```bash
pip install -r src/requirements.txt torch torchvision
dvc pull                                     # photos and models, from the DVC remote
dvc repro evaluate                           # prepare -> train -> export ONNX -> evaluate
dvc repro --single-item cross_validate       # 5-fold cross-validation (long, use a GPU)
dvc metrics show
```

Each run is logged in MLflow, and the new model is registered in Staging. It only goes to Production if it passes the quality gate. Our model was trained on a Kaggle GPU, then its outputs were recorded with `dvc commit`.

## Tests

```bash
pip install -r src/requirements.txt torch torchvision pytest httpx flake8
flake8 .
pytest
cd frontend && npm ci && npm run lint
```

GitHub Actions runs them on every push, then builds the images and deploys them to staging and prod from `main`.
