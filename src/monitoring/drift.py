"""Detect data drift, prediction drift and performance loss from the production logs.

    python -m src.monitoring.drift [--log-dir monitoring/logs]

Writes `drift_report.html` (Evidently) and `monitoring_summary.json` to the log folder.
The API exposes the summary on /metrics, where Prometheus and Grafana read it.
"""

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Optional

import pandas as pd
import yaml

from backend.app.monitoring import IMAGE_FEATURES
from src.models.evaluate import compute_metrics

CONFIG_PATH = Path("configs/monitoring.yaml")
REFERENCE_PATH = Path("monitoring/reference.csv")


def load_config(path: Path = CONFIG_PATH) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> pd.DataFrame:
    """Read a log file, ignoring a last line that is still being written."""
    if not path.is_file():
        return pd.DataFrame()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            rows.append(json.loads(line))
        except ValueError:
            continue
    return pd.DataFrame(rows)


def detect_drift(
    reference: pd.DataFrame, current: pd.DataFrame, config: dict, report_path: Optional[Path] = None
) -> dict:
    """Compare two samples with Evidently (KS test for numbers, chi-square for the class)."""
    from evidently import DataDefinition, Dataset, Report
    from evidently.metrics import ValueDrift

    numeric = IMAGE_FEATURES + ["confidence"]
    definition = DataDefinition(numerical_columns=numeric, categorical_columns=["predicted_class"])
    threshold = config["p_value"]
    metrics = [ValueDrift(column=c, method="ks", threshold=threshold) for c in numeric]
    metrics.append(ValueDrift(column="predicted_class", method="chisquare", threshold=threshold))

    columns = numeric + ["predicted_class"]
    datasets = [
        Dataset.from_pandas(frame[columns].astype({"predicted_class": str}), data_definition=definition)
        for frame in (current, reference)
    ]
    result = Report(metrics).run(current_data=datasets[0], reference_data=datasets[1])
    if report_path is not None:
        result.save_html(str(report_path))

    p_values = {
        item["config"]["column"]: float(item["value"]) for item in result.dict()["metrics"]
    }
    drifted = [c for c in columns if p_values[c] < threshold]
    share = sum(c in drifted for c in IMAGE_FEATURES) / len(IMAGE_FEATURES)
    return {
        "p_values": {c: float(f"{p_values[c]:.4g}") for c in columns},
        "drifted_columns": drifted,
        "drift_share": share,
        "data_drift": share >= config["data_drift_share"],
        "prediction_drift": "predicted_class" in drifted or "confidence" in drifted,
    }


def production_performance(predictions: pd.DataFrame, feedback: pd.DataFrame, config: dict) -> dict:
    """Accuracy and Macro-F1 on the predictions whose true grade was sent to /feedback."""
    result = {"n_feedback": 0, "production_accuracy": None, "production_macro_f1": None,
              "performance_degraded": False}
    if predictions.empty or feedback.empty:
        return result
    latest = feedback.drop_duplicates("prediction_id", keep="last")
    labelled = predictions.merge(latest[["prediction_id", "true_class"]], on="prediction_id")
    labelled = labelled.tail(config["window"])
    result["n_feedback"] = len(labelled)
    if len(labelled) < config["min_feedback"]:
        return result
    metrics = compute_metrics(labelled["true_class"].tolist(), labelled["predicted_class"].tolist())
    result["production_accuracy"] = metrics["accuracy"]
    result["production_macro_f1"] = metrics["macro_f1"]
    result["performance_degraded"] = metrics["macro_f1"] < config["min_macro_f1"]
    return result


def run_monitoring(
    log_dir: Path, reference_path: Path = REFERENCE_PATH, config_path: Path = CONFIG_PATH
) -> dict:
    """Analyse the logs, then write the HTML report and the JSON summary."""
    config = load_config(config_path)
    predictions = read_jsonl(log_dir / "predictions.jsonl")
    feedback = read_jsonl(log_dir / "feedback.jsonl")

    current = predictions.tail(config["drift"]["window"])
    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "n_predictions": len(current),
        "data_drift": None,
        "prediction_drift": None,
        "drift_share": None,
    }
    if len(current) >= config["drift"]["min_samples"]:
        summary.update(detect_drift(
            pd.read_csv(reference_path), current, config["drift"], log_dir / "drift_report.html"
        ))
    summary.update(production_performance(predictions, feedback, config["performance"]))

    log_dir.mkdir(parents=True, exist_ok=True)
    temporary = log_dir / "monitoring_summary.json.tmp"
    temporary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    os.replace(temporary, log_dir / "monitoring_summary.json")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--log-dir", type=Path, default=Path(os.getenv("MONITORING_LOG_DIR", "monitoring/logs"))
    )
    print(json.dumps(run_monitoring(parser.parse_args().log_dir), indent=2))
