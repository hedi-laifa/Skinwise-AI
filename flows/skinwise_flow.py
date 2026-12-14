"""SkinWise AI - Prefect orchestration (ingestion, scheduled retraining, quality gate).

Flows
-----
- ``ingest_flow``   : pulls the latest data/models from the DVC remote and reports
                      whether the pipeline is out of date (new data, new code or new params).
- ``retrain_flow``  : ingest -> retrain with ``dvc repro evaluate`` (prepare -> train ->
                      export_onnx -> evaluate; train.py logs to MLflow and promotes the new
                      version to Production) -> quality gate. If the new model is worse than
                      the previous one, the previous files are restored and the previous
                      MLflow version is promoted back to Production (rollback).

Run
---
    prefect server start                                   # UI on http://127.0.0.1:4200
    prefect config set PREFECT_API_URL=http://127.0.0.1:4200/api
    python -m flows.skinwise_flow                          # registers + serves the schedules

Run once without the server/schedule:
    python -m flows.skinwise_flow --once [--force]
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path
from typing import Optional

from prefect import flow, get_run_logger, task

ROOT = Path(__file__).resolve().parents[1]
METRICS_FILE = ROOT / "eval_metrics.json"
BACKUP_DIR = ROOT / "models" / "_previous"
# Files restored if the new model fails the quality gate
MODEL_FILES = [
    ROOT / "models" / "best_model.pth",
    ROOT / "models" / "best_model.onnx",
    ROOT / "backend" / "app" / "best_model.onnx",
    METRICS_FILE,
]
TRACKING_URI = f"sqlite:///{(ROOT / 'mlruns.db').as_posix()}"
REGISTERED_MODEL = "SkinWise-EfficientNetB0-ACNE04"  # same name as in src/models/train.py
TARGET_STAGE = "evaluate"  # dvc stage: prepare -> train -> export_onnx -> evaluate


# ----------------------------------------------------------------------------- tasks
def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)


@task(name="dvc-pull", retries=2, retry_delay_seconds=15)
def dvc_pull() -> bool:
    """Download the latest data and model artifacts from the DVC remote."""
    logger = get_run_logger()
    try:
        _run(["dvc", "pull"])
        logger.info("dvc pull OK")
        return True
    except subprocess.CalledProcessError as exc:
        # Remote unreachable: continue with the local copy instead of failing the whole flow
        logger.warning("dvc pull failed, using local data. %s", exc.stderr.strip()[-500:])
        return False


@task(name="detect-changes")
def detect_changes() -> list[str]:
    """Return the DVC stages that are out of date (new data, code or params)."""
    logger = get_run_logger()
    out = _run(["dvc", "status", TARGET_STAGE, "--with-deps", "--json"]).stdout.strip() or "{}"
    changed = sorted(json.loads(out).keys())
    logger.info("Out-of-date stages: %s", changed or "none")
    return changed


@task(name="read-metrics")
def read_metrics() -> Optional[dict]:
    if not METRICS_FILE.exists():
        return None
    data = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    return {"accuracy": data.get("accuracy"), "macro_f1": data.get("macro_f1")}


@task(name="production-version")
def production_version() -> Optional[str]:
    """Current Production version in the MLflow Model Registry (None if none)."""
    from mlflow.tracking import MlflowClient

    try:
        versions = MlflowClient(tracking_uri=TRACKING_URI).get_latest_versions(
            REGISTERED_MODEL, stages=["Production"]
        )
        return versions[0].version if versions else None
    except Exception as exc:  # registry not created yet
        get_run_logger().warning("Could not read the MLflow registry: %s", exc)
        return None


@task(name="backup-current-model")
def backup_current_model() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    for f in MODEL_FILES:
        if f.exists():
            shutil.copy2(f, BACKUP_DIR / f"{f.parent.name}__{f.name}")
    get_run_logger().info("Current model backed up to %s", BACKUP_DIR)


@task(name="dvc-repro", retries=1, retry_delay_seconds=30, timeout_seconds=6 * 3600)
def dvc_repro(force: bool) -> None:
    """Retrain + export + evaluate. train.py logs the run to MLflow and registers the model."""
    logger = get_run_logger()
    cmd = ["dvc", "repro", TARGET_STAGE] + (["--force"] if force else [])
    logger.info("Running: %s", " ".join(cmd))
    result = _run(cmd)
    logger.info(result.stdout[-2000:])


@task(name="quality-gate")
def quality_gate(old: Optional[dict], new: Optional[dict], tolerance: float) -> bool:
    """Accept the new model if its test Macro-F1 is not worse than the old one (minus tolerance)."""
    logger = get_run_logger()
    if new is None:
        raise RuntimeError("Evaluation produced no metrics file.")
    if old is None or old.get("macro_f1") is None:
        logger.info("No previous metrics: new model accepted (%s).", new)
        return True
    accepted = new["macro_f1"] >= old["macro_f1"] - tolerance
    logger.info(
        "Macro-F1 old=%.4f new=%.4f (tolerance %.3f) -> %s",
        old["macro_f1"], new["macro_f1"], tolerance, "ACCEPTED" if accepted else "REJECTED",
    )
    return accepted


@task(name="rollback")
def rollback(previous_version: Optional[str]) -> None:
    """Restore the previous model files and promote the previous MLflow version again."""
    from mlflow.tracking import MlflowClient

    logger = get_run_logger()
    for f in MODEL_FILES:
        backup = BACKUP_DIR / f"{f.parent.name}__{f.name}"
        if backup.exists():
            shutil.copy2(backup, f)
    logger.info("Previous model files restored.")

    if previous_version is None:
        return
    client = MlflowClient(tracking_uri=TRACKING_URI)
    for v in client.get_latest_versions(REGISTERED_MODEL, stages=["Production"]):
        if v.version != previous_version:
            client.transition_model_version_stage(REGISTERED_MODEL, v.version, stage="Archived")
    client.transition_model_version_stage(REGISTERED_MODEL, previous_version, stage="Production")
    logger.info("MLflow: version %s is Production again.", previous_version)


@task(name="dvc-push")
def dvc_push() -> None:
    try:
        _run(["dvc", "push"])
        get_run_logger().info("New artifacts pushed to the DVC remote.")
    except subprocess.CalledProcessError as exc:
        get_run_logger().warning("dvc push failed: %s", exc.stderr.strip()[-500:])


# ----------------------------------------------------------------------------- flows
@flow(name="skinwise-ingest", log_prints=True)
def ingest_flow() -> list[str]:
    """Data ingestion: pull from the DVC remote and report what changed."""
    dvc_pull()
    return detect_changes()


@flow(name="skinwise-retrain", log_prints=True)
def retrain_flow(force: bool = False, tolerance: float = 0.01) -> str:
    """Continuous training: retrain only when something changed (or force=True)."""
    logger = get_run_logger()
    changed = ingest_flow()
    if not changed and not force:
        logger.info("Pipeline up to date: no retraining needed.")
        return "skipped"

    old_metrics = read_metrics()
    previous_version = production_version()
    backup_current_model()

    dvc_repro(force=force)

    new_metrics = read_metrics()
    if quality_gate(old_metrics, new_metrics, tolerance):
        dvc_push()
        return "deployed"
    rollback(previous_version)
    return "rolled_back"


# ----------------------------------------------------------------------------- entry point
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SkinWise Prefect flows")
    parser.add_argument("--once", action="store_true", help="Run retrain_flow once, no schedule.")
    parser.add_argument("--force", action="store_true", help="Retrain even if nothing changed.")
    args = parser.parse_args()

    if args.once:
        print(retrain_flow(force=args.force))
    else:
        from prefect import serve

        serve(
            ingest_flow.to_deployment(name="daily-ingest", cron="0 2 * * *"),
            retrain_flow.to_deployment(name="weekly-retrain", cron="0 3 * * 1"),
        )
