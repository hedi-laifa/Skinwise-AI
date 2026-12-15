"""Deploy or roll back the model served by the local API, and keep the MLflow registry in step.

The API reads `models/serving/best_model.onnx` and reloads it when the file changes.

    python -m src.models.serving status
    python -m src.models.serving promote      # serve models/best_model.onnx
    python -m src.models.serving rollback     # serve the previous model again
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Optional

SERVING_DIR = Path("models/serving")
CANDIDATE = Path("models/best_model.onnx")
METRICS_FILE = Path("metrics/eval.json")
REGISTERED_MODEL = "SkinWise-EfficientNetB0-ACNE04"
TRACKING_URI = "sqlite:///mlruns.db"


def _copy_atomic(source: Path, target: Path) -> None:
    """Copy next to the target, then rename, so the API never reads a half-written file."""
    temporary = target.with_suffix(target.suffix + ".tmp")
    shutil.copyfile(source, temporary)
    os.replace(temporary, target)


def _info_path(model: Path) -> Path:
    return model.with_suffix(".json")


def current_info(serving_dir: Path = SERVING_DIR) -> Optional[dict]:
    path = _info_path(serving_dir / "best_model.onnx")
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def promote(
    candidate: Path = CANDIDATE,
    serving_dir: Path = SERVING_DIR,
    registry_version: Optional[str] = None,
    metrics_file: Path = METRICS_FILE,
) -> dict:
    """Serve `candidate`. The model served until now is kept as the rollback target."""
    if not candidate.is_file():
        raise FileNotFoundError(f"No model at '{candidate}'.")
    serving_dir.mkdir(parents=True, exist_ok=True)
    current, previous = serving_dir / "best_model.onnx", serving_dir / "previous_model.onnx"
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()[:12]
    served = current_info(serving_dir)
    if current.is_file() and (served is None or served["model_version"] != digest):
        _copy_atomic(current, previous)
        if served is not None:
            _copy_atomic(_info_path(current), _info_path(previous))
    info = {
        "model_version": digest,
        "registry_version": registry_version,
        "deployed_at": datetime.now(timezone.utc).isoformat(),
        "metrics": json.loads(metrics_file.read_text(encoding="utf-8")) if metrics_file.is_file() else None,
    }
    # The description goes first: the API reads it when it sees the new model
    _info_path(current).write_text(json.dumps(info, indent=2), encoding="utf-8")
    _copy_atomic(candidate, current)
    return info


def rollback(serving_dir: Path = SERVING_DIR) -> Optional[dict]:
    """Swap the served model with the previous one."""
    current, previous = serving_dir / "best_model.onnx", serving_dir / "previous_model.onnx"
    if not previous.is_file():
        raise FileNotFoundError("There is no previous model to roll back to.")
    swap = serving_dir / "swap.tmp"
    for a, b in ((_info_path(current), _info_path(previous)), (current, previous)):
        if a.is_file() and b.is_file():
            shutil.copyfile(a, swap)
            _copy_atomic(b, a)
            os.replace(swap, b)
    return current_info(serving_dir)


# --------------------------------------------------------------------- MLflow Model Registry
def version_in_stage(stage: str, tracking_uri: str = TRACKING_URI) -> Optional[str]:
    """Most recent registry version in a stage, or None."""
    from mlflow.tracking import MlflowClient

    versions = [
        v for v in MlflowClient(tracking_uri=tracking_uri).search_model_versions(f"name='{REGISTERED_MODEL}'")
        if v.current_stage == stage
    ]
    return max(versions, key=lambda v: int(v.version)).version if versions else None


def set_stage(version: str, stage: str, tracking_uri: str = TRACKING_URI) -> None:
    """Move a version to a stage. Moving to Production archives the version that was there."""
    from mlflow.tracking import MlflowClient

    MlflowClient(tracking_uri=tracking_uri).transition_model_version_stage(
        REGISTERED_MODEL, version, stage=stage, archive_existing_versions=(stage == "Production")
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("action", choices=["status", "promote", "rollback"])
    action = parser.parse_args().action
    if action == "promote":
        staged = version_in_stage("Staging")
        info = promote(registry_version=staged or version_in_stage("Production"))
        if staged:
            set_stage(staged, "Production")
    elif action == "rollback":
        info = rollback()
        if info and info.get("registry_version"):
            set_stage(info["registry_version"], "Production")
    else:
        info = current_info()
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
