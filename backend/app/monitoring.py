"""Production monitoring for the API: structured logs, image statistics and Prometheus metrics.

The uploaded photo itself is never stored. Only numeric statistics, the prediction and its
latency are written, one JSON object per line, to `<MONITORING_LOG_DIR>/predictions.jsonl`.
"""

from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import threading
from typing import Dict, Iterator, List, Optional

import numpy as np
from PIL import Image
from prometheus_client import Counter, Gauge, Histogram, REGISTRY
from prometheus_client.core import GaugeMetricFamily
from starlette.requests import Request

logger = logging.getLogger("skinwise.monitoring")

IMAGE_FEATURES: List[str] = ["brightness", "contrast", "saturation", "redness", "sharpness"]

HTTP_REQUESTS = Counter("skinwise_http_requests_total", "HTTP requests", ["method", "route", "status"])
HTTP_LATENCY = Histogram(
    "skinwise_http_request_duration_seconds", "HTTP request duration", ["route"],
    buckets=(0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5),
)
PREDICTIONS = Counter("skinwise_predictions_total", "Predictions per class", ["predicted_class"])
CONFIDENCE = Histogram(
    "skinwise_prediction_confidence", "Confidence of the predicted class",
    buckets=(0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0),
)
INFERENCE_LATENCY = Histogram(
    "skinwise_inference_duration_seconds", "ONNX Runtime inference duration",
    buckets=(0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5, 1),
)
MODEL_LOADED = Gauge("skinwise_model_loaded", "1 when an ONNX model is loaded")

_write_lock = threading.Lock()


class JsonFormatter(logging.Formatter):
    """Format log records as one JSON object per line."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "timestamp": datetime.fromtimestamp(record.created, timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))
        if record.exc_info:
            entry["exception"] = self.formatException(record.exc_info)
        return json.dumps(entry)


def configure_json_logging() -> None:
    """Send the application logs to stderr as JSON."""
    for name in ("skinwise", "backend"):
        app_logger = logging.getLogger(name)
        if not app_logger.handlers:
            handler = logging.StreamHandler()
            handler.setFormatter(JsonFormatter())
            app_logger.addHandler(handler)
        app_logger.setLevel(logging.INFO)


def log_dir() -> Path:
    return Path(os.getenv("MONITORING_LOG_DIR", "monitoring/logs"))


def compute_image_features(image: Image.Image) -> Dict[str, float]:
    """Statistics used to detect data drift (lighting, colour and blur of the photo)."""
    small = image.convert("RGB").resize((224, 224), Image.Resampling.BILINEAR)
    rgb = np.asarray(small, dtype=np.float32) / 255.0
    gray = rgb @ np.array([0.299, 0.587, 0.114], dtype=np.float32)
    high, low = rgb.max(axis=2), rgb.min(axis=2)
    laplacian = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:] - 4.0 * gray[1:-1, 1:-1]
    )
    return {
        "brightness": round(float(gray.mean()), 6),
        "contrast": round(float(gray.std()), 6),
        "saturation": round(float(((high - low) / np.maximum(high, 1e-6)).mean()), 6),
        "redness": round(float((rgb[..., 0] - (rgb[..., 1] + rgb[..., 2]) / 2.0).mean()), 6),
        "sharpness": round(float(laplacian.var()), 8),
    }


def append_jsonl(filename: str, record: dict) -> None:
    """Append a record to a log file. A full or read-only disk must never break the API."""
    try:
        directory = log_dir()
        directory.mkdir(parents=True, exist_ok=True)
        with _write_lock, (directory / filename).open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
    except OSError as exc:
        logger.error("Could not write to %s: %s", filename, exc)


def record_request(request: Request, status_code: int, duration: float) -> None:
    """Update the request metrics, and log the request if it failed."""
    # Use the route template, not the raw URL, so unknown paths cannot create new label values
    route = getattr(request.scope.get("route"), "path", "unmatched")
    HTTP_REQUESTS.labels(request.method, route, str(status_code)).inc()
    HTTP_LATENCY.labels(route).observe(duration)
    if status_code >= 400:
        fields = {"method": request.method, "route": route, "status": status_code,
                  "duration_ms": round(duration * 1000, 2)}
        logger.warning("Request failed", extra={"fields": fields})


def record_prediction(prediction_id: str, image: Image.Image, result: dict, model_version: Optional[str]) -> None:
    """Log one prediction and update the Prometheus metrics."""
    PREDICTIONS.labels(predicted_class=result["predicted_class"]).inc()
    CONFIDENCE.observe(result["confidence"])
    INFERENCE_LATENCY.observe(result["latency_ms"] / 1000.0)
    append_jsonl(
        "predictions.jsonl",
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "environment": os.getenv("APP_ENV", "dev"),
            "prediction_id": prediction_id,
            "model_version": model_version,
            "predicted_class": result["predicted_class_index"],
            "confidence": result["confidence"],
            "latency_ms": result["latency_ms"],
            **compute_image_features(image),
        },
    )


def prediction_exists(prediction_id: str) -> bool:
    path = log_dir() / "predictions.jsonl"
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as handle:
        return any(f'"prediction_id": "{prediction_id}"' in line for line in handle)


def record_feedback(prediction_id: str, true_class: int) -> None:
    append_jsonl(
        "feedback.jsonl",
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "prediction_id": prediction_id,
            "true_class": true_class,
        },
    )


class MonitoringSummaryCollector:
    """Expose the last result of `src.monitoring.drift` (monitoring_summary.json) to Prometheus."""

    GAUGES = {
        "data_drift": "1 when the last monitoring run found data drift",
        "prediction_drift": "1 when the last monitoring run found prediction drift",
        "drift_share": "Share of image features that drifted",
        "production_macro_f1": "Macro-F1 on predictions labelled through /feedback",
        "production_accuracy": "Accuracy on predictions labelled through /feedback",
        "performance_degraded": "1 when the production Macro-F1 is below its threshold",
    }

    def collect(self) -> Iterator[GaugeMetricFamily]:
        try:
            summary = json.loads((log_dir() / "monitoring_summary.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        for key, description in self.GAUGES.items():
            if summary.get(key) is not None:
                yield GaugeMetricFamily(f"skinwise_{key}", description, value=float(summary[key]))


REGISTRY.register(MonitoringSummaryCollector())
