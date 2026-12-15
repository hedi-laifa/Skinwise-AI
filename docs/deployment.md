# Deployment guide

Needs: Docker Desktop, Git, and Python 3.11 for the commands that run outside Docker.

## 1. Run everything on your computer

```bash
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml up -d --build
docker compose -f docker-compose.prefect.yml up -d --build
```

On Windows, `start_mlops.bat` does both and opens the pages.

| Page | Address |
|---|---|
| App | http://localhost:5173 |
| API docs (Swagger) | http://localhost:8000/docs |
| Grafana (admin / admin) | http://localhost:3000 |
| Prometheus alerts | http://localhost:9090/alerts |
| Prefect | http://localhost:4200 |
| MLflow | http://localhost:5000, after `mlflow ui --backend-store-uri sqlite:///mlruns.db --port 5000` |

Check the result: `python scripts/smoke_test.py http://localhost:5173`

If the local DVC remote is not in `C:\Users\<you>\dvc-remote`, set `DVC_REMOTE_DIR` before starting Prefect.

## 2. Share the data and the model (once)

The default DVC remote is a folder on one computer. GitHub Actions and other people need one online.
With DagsHub (free):

1. Sign in on https://dagshub.com with GitHub and connect the `Skinwise-AI` repository.
2. On your computer, with a token from your DagsHub settings:

   ```bash
   dvc remote add shared https://dagshub.com/<user>/Skinwise-AI.dvc
   dvc remote modify --local shared auth basic
   dvc remote modify --local shared user <user>
   dvc remote modify --local shared password <token>
   dvc push -r shared
   git add .dvc/config && git commit -m "chore: add shared DVC remote"
   ```

   `--local` keeps the token out of Git.
3. On GitHub, in Settings > Secrets and variables > Actions, add the variable `DVC_REMOTE_URL` (the address
   above) and the secrets `DVC_USER` and `DVC_PASSWORD`.

Other people then get everything with `dvc pull -r shared`.

Check the licence of ACNE04 before you make the photos public. A private DagsHub repository also works.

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
   dvc push -r shared
   git add dvc.lock data/raw/acne_1024.dvc eval_metrics.json monitoring/reference.csv
   git commit -m "model: retrained with new photos" && git push
   ```

Training on a CPU is slow. Retraining is also started by the monitoring flow, at most once every 7 days
(`configs/monitoring.yaml`).

## Problems

| Symptom | Cause |
|---|---|
| `/predict` returns 503 | No model: run `dvc pull`, then build again |
| CD fails with "DVC_REMOTE_URL is not set" | Step 2 is not done |
| Grafana tiles show "No data yet" | The monitoring flow has not run, or there are fewer than 50 predictions |
| `dvc pull failed` in Prefect | `DVC_REMOTE_DIR` does not point to the DVC remote folder |
