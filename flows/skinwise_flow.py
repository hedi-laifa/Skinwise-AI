"""SkinWise AI - Prefect orchestration (ingestion, monitoring, continuous training).

Flows
-----
- ``ingest_flow``   : pull data/models from the DVC remote, add the new labelled photos found in
                      data/incoming/, and report which DVC stages are out of date.
- ``monitor_flow``  : analyse the prediction logs (drift, production performance), send an alert and
                      start a retraining when the model is degraded or the data has drifted.
- ``retrain_flow``  : ingest -> ``dvc repro evaluate`` (train.py registers the model in Staging) ->
                      quality gate. Accepted: Production + served by the API. Rejected: archived, the
                      previous files are restored and the API keeps serving the previous model.

Run
---
    python -m flows.skinwise_flow                  # registers + serves the three schedules
    python -m flows.skinwise_flow --once [--force] # one retrain_flow run, without the schedule
"""

from __future__ import annotations

import argparse
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import Optional
import urllib.request

from prefect import flow, get_run_logger, task
import yaml

from backend.app.monitoring import append_jsonl
from src.deployment import serving

ROOT = Path(__file__).resolve().parents[1]
METRICS_FILE = ROOT / "eval_metrics.json"
BACKUP_DIR = ROOT / "models" / "_previous"
# Files restored if the new model fails the quality gate
MODEL_FILES = [
    ROOT / "models" / "best_model.pth",
    ROOT / "models" / "best_model.onnx",
    ROOT / "backend" / "app" / "best_model.onnx",
    METRICS_FILE,
    ROOT / "dvc.lock",
]
TRACKING_URI = f"sqlite:///{(ROOT / 'mlruns.db').as_posix()}"
SERVING_DIR = ROOT / "models" / "serving"
DATASET = "data/raw/acne_1024"
STATE_FILE = ROOT / "monitoring" / "logs" / "retraining_state.json"
# Everything that decides the result of a training run
TRAINING_INPUTS = [
    "params.yaml", "data/raw/acne_1024.dvc", "src/data/dataset.py", "src/data/transforms.py",
    "src/models/architecture.py", "src/models/train.py",
]
TARGET_STAGE = "evaluate"  # dvc stage: prepare -> train -> export_onnx -> evaluate


# ----------------------------------------------------------------------------- helpers
def _run(cmd: list[str]) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, check=True)


def _remote() -> list[str]:
    """DVC remote to use. In Docker, DVC_REMOTE=docker points to the mounted folder."""
    name = os.getenv("DVC_REMOTE")
    return ["-r", name] if name else []


def _config() -> dict:
    return yaml.safe_load((ROOT / "configs" / "monitoring.yaml").read_text(encoding="utf-8"))


def _read_state() -> dict:
    return json.loads(STATE_FILE.read_text(encoding="utf-8")) if STATE_FILE.is_file() else {}


def _update_state(**values: str) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps({**_read_state(), **values}, indent=2), encoding="utf-8")


def _training_fingerprint() -> str:
    digest = hashlib.sha256()
    for name in TRAINING_INPUTS:
        digest.update((ROOT / name).read_bytes().replace(b"\r\n", b"\n"))
    return digest.hexdigest()


def send_alert(message: str) -> None:
    """Write the alert to alerts.jsonl, and post it to ALERT_WEBHOOK_URL (Slack/Discord) if set."""
    append_jsonl("alerts.jsonl", {"timestamp": datetime.now(timezone.utc).isoformat(), "message": message})
    url = os.getenv("ALERT_WEBHOOK_URL")
    if not url:
        return
    body = json.dumps({"text": message, "content": message}).encode()
    request = urllib.request.Request(
        url, data=body, headers={"Content-Type": "application/json", "User-Agent": "skinwise"}
    )
    try:
        urllib.request.urlopen(request, timeout=10).close()
    except OSError as exc:
        print(f"Alert webhook failed: {exc}")


def alert_on_failure(flow_, flow_run, state) -> None:
    send_alert(f"Flow {flow_.name} ({flow_run.name}) failed: {state.message}")


# ----------------------------------------------------------------------------- tasks


@task(name="dvc-pull", retries=2, retry_delay_seconds=15)
def dvc_pull() -> bool:
    """Download the latest data and model artifacts from the DVC remote."""
    logger = get_run_logger()
    try:
        _run(["dvc", "pull", "--allow-missing", *_remote()])
        logger.info("dvc pull OK")
        return True
    except subprocess.CalledProcessError as exc:
        # Remote unreachable: continue with the local copy instead of failing the whole flow
        logger.warning("dvc pull failed, using local data. %s", exc.stderr.strip()[-500:])
        return False


@task(name="add-new-photos")
def add_new_photos() -> int:
    """Move the photos of data/incoming/ into the dataset and version it with DVC."""
    from src.data.ingest import ingest

    logger = get_run_logger()
    result = ingest(ROOT / "data" / "incoming", ROOT / DATASET)
    logger.info("New photos: %s", result)
    if result["accepted"]:
        _run(["dvc", "add", DATASET])
        logger.info("Dataset changed: commit %s.dvc to Git.", DATASET)
    return result["accepted"]


@task(name="detect-changes")
def detect_changes() -> list[str]:
    """Return the DVC stages that are out of date (new data, code or params)."""
    logger = get_run_logger()
    out = _run([
        "dvc", "status", TARGET_STAGE, "--with-deps", "--json"
    ]).stdout.strip() or "{}"
    changed = sorted(json.loads(out).keys())
    logger.info("Out-of-date stages: %s", changed or "none")
    return changed


@task(name="read-metrics")
def read_metrics() -> Optional[dict]:
    if not METRICS_FILE.exists():
        return None
    data = json.loads(METRICS_FILE.read_text(encoding="utf-8"))
    return {"accuracy": data.get("accuracy"), "macro_f1": data.get("macro_f1")}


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
    try:
        logger.info(_run(cmd).stdout[-2000:])
    except subprocess.CalledProcessError as exc:
        logger.error("dvc repro failed:\n%s\n%s", exc.stdout[-1500:], exc.stderr[-3000:])
        raise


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


@task(name="restore-previous-files")
def restore_previous_files() -> None:
    for f in MODEL_FILES:
        backup = BACKUP_DIR / f"{f.parent.name}__{f.name}"
        if backup.exists():
            shutil.copy2(backup, f)
    get_run_logger().info("Previous model files restored.")


@task(name="deploy-model")
def deploy_model() -> dict:
    """Serve the new model (the API reloads it) and move it to Production in MLflow."""
    version = serving.version_in_stage("Staging", TRACKING_URI)
    info = serving.promote(ROOT / "models" / "best_model.onnx", SERVING_DIR, registry_version=version)
    if version:
        serving.set_stage(version, "Production", TRACKING_URI)
    get_run_logger().info("Model deployed: %s", info)
    return info


@task(name="archive-rejected-model")
def archive_rejected_model() -> None:
    version = serving.version_in_stage("Staging", TRACKING_URI)
    if version:
        serving.set_stage(version, "Archived", TRACKING_URI)
    get_run_logger().info("MLflow: version %s archived, Production unchanged.", version)


@task(name="refresh-drift-reference")
def refresh_drift_reference() -> None:
    """The reference holds the predictions of the served model, so it changes with the model."""
    _run(["dvc", "repro", "--single-item", "build_reference"])


@task(name="analyse-production-logs")
def analyse_production_logs() -> dict:
    from src.monitoring.drift import run_monitoring

    log_dir = ROOT / os.getenv("MONITORING_LOG_DIR", "monitoring/logs")
    summary = run_monitoring(log_dir, ROOT / "monitoring" / "reference.csv", ROOT / "configs" / "monitoring.yaml")
    get_run_logger().info("Monitoring summary: %s", json.dumps(summary))
    return summary


@task(name="dvc-push")
def dvc_push() -> None:
    try:
        _run(["dvc", "push", *_remote()])
        get_run_logger().info("New artifacts pushed to the DVC remote.")
    except subprocess.CalledProcessError as exc:
        get_run_logger().warning("dvc push failed: %s", exc.stderr.strip()[-500:])


# ----------------------------------------------------------------------------- flows
@flow(name="skinwise-ingest", log_prints=True, on_failure=[alert_on_failure])
def ingest_flow() -> list[str]:
    """Data ingestion: pull, add the new labelled photos, report what changed."""
    dvc_pull()
    if add_new_photos():
        dvc_push()
    return detect_changes()


@flow(name="skinwise-retrain", log_prints=True, on_failure=[alert_on_failure])
def retrain_flow(force: bool = False, tolerance: Optional[float] = None) -> str:
    """Continuous training: retrain when something changed (or force=True), deploy if good enough."""
    logger = get_run_logger()
    changed = ingest_flow()
    if not changed and not force:
        logger.info("Pipeline up to date: no retraining needed.")
        return "skipped"
    fingerprint = _training_fingerprint()
    if not force and _read_state().get("rejected_fingerprint") == fingerprint:
        logger.info("These data, code and params already gave a rejected model: not retraining.")
        return "skipped"

    if tolerance is None:
        tolerance = _config()["quality_gate"]["tolerance"]
    old_metrics = read_metrics()
    backup_current_model()
    try:
        dvc_repro(force=force)
        accepted = quality_gate(old_metrics, read_metrics(), tolerance)
    except Exception:
        restore_previous_files()  # dvc deletes the old outputs before it trains
        raise

    if accepted:
        info = deploy_model()
        refresh_drift_reference()
        dvc_push()
        send_alert(f"New model {info['model_version']} deployed.")
        return "deployed"
    archive_rejected_model()
    restore_previous_files()
    _update_state(rejected_fingerprint=fingerprint)
    send_alert("Retrained model rejected by the quality gate. The previous model is still served.")
    return "rejected"


@flow(name="skinwise-monitor", log_prints=True, on_failure=[alert_on_failure])
def monitor_flow(retrain: bool = True) -> str:
    """Check drift and production performance, and retrain when the metrics degrade."""
    logger = get_run_logger()
    summary = analyse_production_logs()
    problems = [k for k in ("performance_degraded", "data_drift", "prediction_drift") if summary.get(k)]
    if not problems:
        return "healthy"
    send_alert(f"Monitoring found: {', '.join(problems)}. See drift_report.html.")
    if not retrain:
        return "alert"

    cooldown = timedelta(days=_config()["retraining"]["cooldown_days"])
    last = _read_state().get("last_triggered")
    now = datetime.now(timezone.utc)
    if last and now - datetime.fromisoformat(last) < cooldown:
        logger.info("A retraining was already triggered on %s: waiting for the cooldown.", last)
        return "cooldown"
    _update_state(last_triggered=now.isoformat())
    logger.info("Retraining triggered. Add recent labelled photos to data/incoming/ for a real gain.")
    return retrain_flow(force=True)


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
            monitor_flow.to_deployment(name="monitor", cron="0 */6 * * *"),
            retrain_flow.to_deployment(name="weekly-retrain", cron="0 3 * * 1"),
        )
