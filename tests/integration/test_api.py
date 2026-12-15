"""API tested with a real ONNX model (no mock): endpoints, payload, latency, logs, hot reload.

The trained model is used when it is on disk. Otherwise (CI) the same architecture is exported
with random weights: the predictions are meaningless but the whole serving path is exercised.
"""

from io import BytesIO
import json
import os
from pathlib import Path
import shutil
import statistics

from fastapi.testclient import TestClient
from PIL import Image
import pytest
import torch
import yaml

from backend.app.inference import AcneClassifier
from backend.app.main import app
from src.models.architecture import build_efficientnet_b0
from src.models.train import export_model_to_onnx

CONFIG = yaml.safe_load(Path("configs/monitoring.yaml").read_text(encoding="utf-8"))
TRAINED_MODEL = Path("models/best_model.onnx")
EXAMPLES = Path("frontend/public/examples")


def _random_model(folder: Path, seed: int) -> Path:
    torch.manual_seed(seed)
    weights = folder / f"{seed}.pth"
    torch.save(build_efficientnet_b0(pretrained=False).state_dict(), weights)
    return export_model_to_onnx(weights, folder / f"{seed}.onnx", backend_copy_path=None)


@pytest.fixture(scope="module")
def models(tmp_path_factory: pytest.TempPathFactory) -> list:
    folder = tmp_path_factory.mktemp("models")
    first = TRAINED_MODEL if TRAINED_MODEL.is_file() else _random_model(folder, 1)
    return [first, _random_model(folder, 2)]


@pytest.fixture()
def served(models: list, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    model = tmp_path / "best_model.onnx"
    shutil.copyfile(models[0], model)
    monkeypatch.setenv("ONNX_MODEL_PATH", str(model))
    monkeypatch.setenv("MONITORING_LOG_DIR", str(tmp_path / "logs"))
    monkeypatch.setitem(app.state._state, "classifier", AcneClassifier())
    with TestClient(app) as client:
        yield client, model, tmp_path / "logs"


def _predict(client: TestClient, name: str = "severe.jpg"):
    return client.post("/predict", files={"file": (name, (EXAMPLES / name).read_bytes(), "image/jpeg")})


def test_predict_payload_and_log(served) -> None:
    client, _, logs = served
    response = _predict(client)
    assert response.status_code == 200
    body = response.json()
    assert sum(body["probabilities"].values()) == pytest.approx(1.0, abs=1e-4)
    assert body["predicted_class"] == max(body["probabilities"], key=body["probabilities"].get)

    record = json.loads((logs / "predictions.jsonl").read_text().splitlines()[-1])
    assert record["prediction_id"] == body["prediction_id"]
    assert record["model_version"] == client.get("/health").json()["model_version"]
    assert 0 < record["brightness"] < 1


def test_inference_latency_is_within_the_target(served) -> None:
    client, _, _ = served
    latencies = [_predict(client).json()["latency_ms"] for _ in range(20)]
    assert statistics.median(latencies) < CONFIG["success_criteria"]["max_inference_latency_ms"]


def test_gradcam_returns_a_png(served) -> None:
    client, _, _ = served
    response = client.post("/predict/visualize", files={"file": ("a.jpg", (EXAMPLES / "mild.jpg").read_bytes())})
    assert response.status_code == 200
    assert Image.open(BytesIO(response.content)).format == "PNG"


def test_feedback(served) -> None:
    client, _, logs = served
    prediction_id = _predict(client).json()["prediction_id"]
    sent = client.post("/feedback", json={"prediction_id": prediction_id, "true_class_index": 2})
    assert sent.status_code == 200
    assert json.loads((logs / "feedback.jsonl").read_text())["true_class"] == 2
    assert client.post("/feedback", json={"prediction_id": "0" * 32, "true_class_index": 2}).status_code == 404
    assert client.post("/feedback", json={"prediction_id": prediction_id, "true_class_index": 9}).status_code == 422


def test_metrics_endpoint(served) -> None:
    client, _, logs = served
    _predict(client)
    (logs / "monitoring_summary.json").write_text(json.dumps({"data_drift": True, "production_macro_f1": None}))
    text = client.get("/metrics").text
    assert "skinwise_model_loaded 1.0" in text
    assert "skinwise_data_drift 1.0" in text
    assert "skinwise_production_macro_f1" not in text
    assert 'route="/predict",status="200"' in text


def test_new_model_is_loaded_without_restart_and_broken_one_is_ignored(served, models: list) -> None:
    client, model, _ = served
    first = client.get("/health").json()["model_version"]

    replacement = model.with_suffix(".tmp")
    shutil.copyfile(models[1], replacement)
    os.replace(replacement, model)
    second = client.get("/health").json()["model_version"]
    assert second != first

    model.write_bytes(b"not a model")
    assert client.get("/health").json()["model_version"] == second
    assert _predict(client).status_code == 200


@pytest.mark.skipif(not TRAINED_MODEL.is_file(), reason="trained model not available (dvc pull)")
def test_trained_model_meets_the_success_criteria() -> None:
    metrics = json.loads(Path("metrics/eval.json").read_text())
    assert metrics["macro_f1"] >= CONFIG["success_criteria"]["min_test_macro_f1"]
    assert metrics["accuracy"] >= CONFIG["success_criteria"]["min_test_accuracy"]
