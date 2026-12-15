# Architecture

## The whole system

```mermaid
flowchart TB
    subgraph data [Data and training]
        incoming[data/incoming<br>new labelled photos] --> ingest[Prefect: ingest<br>every day]
        dvc[(DVC remote<br>data + models)] <--> ingest
        ingest --> pipeline[dvc repro<br>prepare, train, export, evaluate]
        pipeline --> mlflow[(MLflow<br>runs + Model Registry)]
        pipeline --> gate{Quality gate<br>Macro-F1 on the<br>frozen test set}
    end

    subgraph local [Dev environment]
        gate -- accepted --> serving[models/serving]
        serving -- hot reload --> api[FastAPI + ONNX Runtime]
        web[React + nginx] -- /api --> api
    end

    subgraph monitoring [Monitoring]
        api -- /metrics --> prom[Prometheus<br>7 alert rules] --> grafana[Grafana]
        api --> logs[predictions.jsonl<br>feedback.jsonl]
        logs --> monitor[Prefect: monitor<br>every 6 h, Evidently]
        monitor -- summary --> api
    end

    monitor -- drift or low Macro-F1 --> pipeline
    gate -- rejected --> archived[Archived in MLflow<br>previous model kept]

    subgraph cicd [CI/CD]
        git[Push to GitHub] --> ci[CI: lint, unit tests,<br>integration tests]
        ci --> build[Build images<br>push to GHCR] --> staging[Staging<br>smoke test] --> prod[Prod<br>smoke test]
        prod -- failure --> rollback[Previous tag]
    end
    gate -- release "model" --> build
```

## Environments

| | Dev | Staging | Prod |
|---|---|---|---|
| Images | built from the local code | from GHCR | from GHCR, same tag as staging |
| Started by | `docker compose --profile mlops up` | CD, or `deploy/deploy.sh staging TAG` | CD after staging, or `deploy/deploy.sh prod TAG` |
| Model | `models/serving/` (hot reload), else the one in the image | inside the image | inside the image |
| App / API | 5173 / 8000 | 5174 / 8001 | 8080 / 8002 |
| Grafana / Prometheus | 3000 / 9090 | 3001 / 9091 | 3002 / 9092 |

## Life of a model

1. `dvc repro evaluate` trains it. `train.py` logs the run and registers the model in **Staging**.
2. The quality gate compares its Macro-F1 on the test set with the previous model. The test set is
   frozen: new photos only go to the train and validation splits.
3. Accepted: the model goes to **Production** in MLflow and is copied to `models/serving/`. The dev API
   reloads it without a restart. Rejected: it is **Archived** and nothing changes for the users.
4. Upload the model to the GitHub release `model`, commit `dvc.lock` and push. The CD checks that the file is
   the version of `dvc.lock`, builds an image that contains it, and deploys it to staging, then prod.

## Choices

| Choice | Reason |
|---|---|
| ONNX Runtime for serving | The API image does not need PyTorch |
| Macro-F1 for the gate and the alerts | The classes are imbalanced (45 % moderate, 7 % very severe) |
| Drift on image statistics | Brightness, contrast, saturation, redness and sharpness are easy to explain, and no photo has to be stored |
| Validation split as drift reference | The model is over-confident on its training images |
| Model inside the staging and prod images | One tag identifies code and model, so a rollback restores both |
