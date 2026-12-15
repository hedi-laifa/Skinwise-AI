"""Drift detection and production performance."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from backend.app.monitoring import IMAGE_FEATURES
from src.monitoring.drift import detect_drift, load_config, production_performance, read_jsonl, run_monitoring

CONFIG = load_config()


def _sample(n: int, seed: int, shift: float = 0.0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame({name: rng.normal(0.5 + shift, 0.1, n) for name in IMAGE_FEATURES})
    frame["confidence"] = rng.uniform(0.6, 1.0, n)
    frame["predicted_class"] = np.arange(n) % 4
    frame["prediction_id"] = [f"{seed}-{i}" for i in range(n)]
    return frame


def test_no_drift_on_the_same_distribution() -> None:
    result = detect_drift(_sample(200, 1), _sample(200, 2), CONFIG["drift"])
    assert not result["data_drift"] and not result["prediction_drift"]


def test_shifted_images_are_data_drift() -> None:
    result = detect_drift(_sample(200, 1), _sample(200, 2, shift=0.3), CONFIG["drift"])
    assert result["data_drift"] and result["drift_share"] == 1.0


def test_other_class_mix_is_prediction_drift() -> None:
    current = _sample(200, 2)
    current["predicted_class"] = 3
    result = detect_drift(_sample(200, 1), current, CONFIG["drift"])
    assert result["prediction_drift"] and not result["data_drift"]


@pytest.mark.parametrize("correct, degraded", [(True, False), (False, True)])
def test_performance_uses_the_feedback(correct: bool, degraded: bool) -> None:
    predictions = _sample(40, 3)
    truth = predictions["predicted_class"] if correct else (predictions["predicted_class"] + 1) % 4
    feedback = pd.DataFrame({"prediction_id": predictions["prediction_id"], "true_class": truth})
    result = production_performance(predictions, feedback, CONFIG["performance"])
    assert result["n_feedback"] == 40 and result["performance_degraded"] is degraded


def test_too_few_predictions_give_no_decision(tmp_path: Path) -> None:
    (tmp_path / "predictions.jsonl").write_text(json.dumps({"prediction_id": "a", "predicted_class": 1}) + "\n{bro")
    assert len(read_jsonl(tmp_path / "predictions.jsonl")) == 1
    summary = run_monitoring(tmp_path)
    assert summary["data_drift"] is None and summary["performance_degraded"] is False
