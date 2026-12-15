# Deployment guide

Needs: Docker Desktop, Git, and Python 3.11 for the commands that run outside Docker.

## 1. Run everything on your computer

```bash
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d --build
docker compose -f docker-compose.prefect.yml up -d --build
```

On Windows, `START_SKINWISE.bat` does both, opens the pages, and has a menu to send demo photos and to stop everything.

| Page | Address |
|---|---|
| App | http://localhost:5173 |
| API docs (Swagger) | http://localhost:8000/docs |
| Grafana (no login needed to read, admin / admin to edit) | http://localhost:3000/d/skinwise |
| Prometheus alerts | http://localhost:9090/alerts |
| Prefect | http://localhost:4200 |
| MLflow | http://localhost:5000 |

Check the result: `python scripts/smoke_test.py http://localhost:5173`

If the local DVC remote is not in `C:\Users\<you>\dvc-remote`, set `DVC_REMOTE_DIR` before starting Prefect.

## 2. Put the model online

The data and all the models are in the default DVC remote, a folder on one computer. GitHub Actions only needs
the served model, which is also stored on the `dvc-models` branch of this repository:

```bash
python scripts/publish_model.py
git push origin dvc-models
```

Anyone can then get it, without an account, as long as the repository is public:

```bash
dvc pull -r github models/best_model.onnx
```

The photos are not on this branch. To train on another computer, download ACNE04 from its authors, or copy the
DVC remote folder. Any online DVC remote (S3, GCS) can be added with `dvc remote add`.

## 3. Prepare the environments on GitHub (once)

In Settings > Environments, create `staging` and `production`. Add yourself as a required reviewer of
`production` if you want to approve each release.

## 4. Deploy

Push to `main`. When the CI passes, `cd.yml` downloads the model with DVC, builds the two images, pushes them
to `ghcr.io/hedi-laifa/` with the tag `sha-<commit>`, deploys to staging, runs the smoke test, then does the
same for prod.

## 5. Deploy on your own machine

By default the staging and prod jobs run on a temporary GitHub machine: the deployment is really started and
tested, then it disappears. To keep it running:

1. Install a runner: Settings > Actions > Runners > New self-hosted runner.
2. Add the Actions variable `DEPLOY_RUNNER` with the value `self-hosted`.

On a public repository, a self-hosted runner can be abused through pull requests. Keep "Require approval for all
external contributors" on (Settings > Actions > General), or make the repository private.

By hand, without GitHub (Git Bash on Windows; set `PYTHON=python` if `python3` does not exist):

```bash
docker login ghcr.io
bash scripts/deploy.sh staging sha-1a2b3c4d5e6f
bash scripts/deploy.sh prod sha-1a2b3c4d5e6f
```

## 6. Roll back

| What | How |
|---|---|
| A deployment fails its smoke test | Automatic: `deploy.sh` restores the previous tag |
| Prod, by hand | `bash scripts/deploy.sh prod --rollback`, or Actions > SkinWise AI - CD > Run workflow > Roll prod back |
| The dev model | `python -m src.deployment.serving rollback` (files and MLflow registry) |

The GitHub rollback needs a self-hosted runner: a temporary machine does not remember the previous version.

## 7. Update the model

1. Put new labelled photos in `data/incoming/mild`, `moderate`, `severe` or `very_severe`.
2. The daily ingest flow adds them, and the weekly flow retrains. To do it now: Prefect > Deployments >
   `weekly-retrain` > Run.
3. If the model is accepted, publish it:

   ```bash
   python scripts/publish_model.py
   git add dvc.lock data/raw/acne_1024.dvc eval_metrics.json monitoring/reference.csv
   git commit -m "model: retrained with new photos" && git push origin HEAD dvc-models
   ```

Training on a CPU is slow. Retraining is also started by the monitoring flow, at most once every 7 days
(`configs/monitoring.yaml`).

## Problems

| Symptom | Cause |
|---|---|
| `/predict` returns 503 | No model: run `dvc pull -r github models/best_model.onnx`, copy the file to `backend/app/`, then build again |
| CD fails with "The model of dvc.lock is not on the dvc-models branch" | Step 2 is not done for this model |
| Grafana tiles show "No data yet" | The monitoring flow has not run, or there are fewer than 50 predictions |
| `dvc pull failed` in Prefect | `DVC_REMOTE_DIR` does not point to the DVC remote folder |
