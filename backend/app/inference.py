"""ONNX Runtime wrapper around the SkinWise EfficientNet-B0 acne severity classifier."""

import hashlib
import io
import json
import logging
import os
from pathlib import Path
import time
from typing import Dict, List, Optional

import numpy as np
import onnxruntime as ort
from PIL import Image

logger = logging.getLogger(__name__)

CLASS_NAMES: List[str] = [
    "Mild (Level 0)",
    "Moderate (Level 1)",
    "Severe (Level 2)",
    "Very Severe (Level 3)",
]

INPUT_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

DEFAULT_MODEL_PATH = Path("backend/app/best_model.onnx")   # the model inside the Docker image
DEFAULT_METRICS_PATH = Path("metrics/eval.json")           # its scores on the test split


def preprocess(image: Image.Image) -> np.ndarray:
    """Resize to 224x224 and normalize with the ImageNet statistics. Returns a (1, 3, 224, 224) tensor."""
    resized = image.convert("RGB").resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    normalized = (np.asarray(resized, dtype=np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(np.transpose(normalized, (2, 0, 1))[np.newaxis], dtype=np.float32)


def softmax(logits: np.ndarray) -> np.ndarray:
    """Numerically stable softmax of the logits of one image."""
    flat = np.asarray(logits, dtype=np.float64).reshape(-1)
    exp = np.exp(flat - flat.max())
    return exp / exp.sum()


class AcneClassifier:
    """Loads the ONNX model, reloads it when the file changes, and runs the predictions.

    The model is read from ONNX_MODEL_PATH (the one promoted by the retraining flow) when that file
    exists, and from the Docker image otherwise.
    """

    def __init__(self, default_path: Path | str = DEFAULT_MODEL_PATH) -> None:
        self.default_path = Path(default_path)
        self.path = self.default_path
        self.session: Optional[ort.InferenceSession] = None
        self.weights: Optional[np.ndarray] = None
        self.version: Optional[str] = None
        self.metrics: Optional[dict] = None
        self._loaded_file: Optional[tuple[str, int]] = None

    @property
    def is_loaded(self) -> bool:
        return self.session is not None

    def refresh(self) -> None:
        """Load the model when it appears, and again when a promotion or a rollback replaces it."""
        promoted = os.getenv("ONNX_MODEL_PATH")
        path = Path(promoted) if promoted and Path(promoted).is_file() else self.default_path
        if not path.is_file():
            return
        current_file = (str(path), path.stat().st_mtime_ns)
        if current_file == self._loaded_file:
            return
        self._loaded_file = current_file   # a broken file is tried only once
        try:
            session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            weights = load_classifier_weights(path)
        except Exception:
            logger.exception("Could not load '%s': the current model is kept.", path)
            return
        self.session, self.weights, self.path = session, weights, path
        self.version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        self.metrics = self._read_metrics(path)
        logger.info("Model %s loaded from '%s'.", self.version, path)

    def _read_metrics(self, path: Path) -> Optional[dict]:
        """Scores of the model: next to a promoted model, or in metrics/eval.json."""
        try:
            if path == self.default_path:
                scores = json.loads(DEFAULT_METRICS_PATH.read_text(encoding="utf-8"))
            else:
                scores = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))["metrics"]
            return {"split": "test", **{key: scores[key] for key in ("n_samples", "accuracy", "macro_f1")}}
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def _run(self, image: Image.Image) -> List[np.ndarray]:
        if self.session is None:
            raise RuntimeError("No ONNX model is loaded.")
        return self.session.run(None, {self.session.get_inputs()[0].name: preprocess(image)})

    def predict(self, image: Image.Image) -> Dict:
        """Return the predicted grade, the four probabilities and the inference time."""
        start = time.perf_counter()
        logits = self._run(image)[0]
        latency_ms = (time.perf_counter() - start) * 1000.0
        probs = softmax(logits)
        index = int(np.argmax(probs))
        return {
            "predicted_class": CLASS_NAMES[index],
            "predicted_class_index": index,
            "confidence": round(float(probs[index]), 6),
            "latency_ms": round(latency_ms, 3),
            "probabilities": {name: round(float(p), 6) for name, p in zip(CLASS_NAMES, probs)},
        }

    def explain(self, image: Image.Image) -> tuple[bytes, str]:
        """Return the Grad-CAM overlay (PNG bytes) and the class that it explains."""
        outputs = self._run(image)
        if len(outputs) < 2 or self.weights is None:
            raise RuntimeError("The ONNX model has no 'features' output, so Grad-CAM cannot be computed.")
        index = int(np.argmax(outputs[0]))
        heatmap = compute_gradcam(outputs[1][0], self.weights[index])
        return render_gradcam_png(image, heatmap), CLASS_NAMES[index]


# ---------------------------------------------------------------------------
# Grad-CAM without PyTorch
# ---------------------------------------------------------------------------
# EfficientNet-B0 ends with: last conv block -> GlobalAvgPool -> Linear(1280 -> 4).
# For this head, the Grad-CAM gradient of class score y_c w.r.t. every position of
# feature map A_k is exactly W[c, k] / (H * W). So Grad-CAM only needs:
#   * the last conv feature maps   -> second output "features" of the ONNX model
#   * the classifier weights W     -> read from the ONNX file itself
# This gives the same heatmap as the autograd version in src/utils/gradcam.py,
# using NumPy only, so it runs inside the lightweight Docker image.

def load_classifier_weights(model_path: str | Path) -> Optional[np.ndarray]:
    """Read the final Linear layer weights (shape `(num_classes, channels)`) from an ONNX file.

    Returns `None` if the graph has no Gemm/MatMul layer producing the logits.
    """
    import onnx  # imported lazily: only needed once, when the weights are first loaded
    from onnx import numpy_helper

    model = onnx.load(str(model_path))
    graph = model.graph
    initializers = {init.name: init for init in graph.initializer}
    logits_name = graph.output[0].name

    for node in graph.node:
        if logits_name not in node.output or node.op_type not in {"Gemm", "MatMul"}:
            continue
        weight_name = node.input[1]
        if weight_name not in initializers:
            return None
        weights = numpy_helper.to_array(initializers[weight_name]).astype(np.float32)
        trans_b = next((attr.i for attr in node.attribute if attr.name == "transB"), 0)
        # Gemm(transB=1) stores W as (classes, channels); MatMul/Gemm(transB=0) as (channels, classes)
        return weights if (node.op_type == "Gemm" and trans_b == 1) else weights.T
    return None


def compute_gradcam(
    features: np.ndarray,
    class_weights: np.ndarray,
    output_size: tuple[int, int] = INPUT_SIZE,
) -> np.ndarray:
    """Compute a Grad-CAM heatmap in `[0, 1]` from feature maps and one class's weights.

    Args:
        features: Last conv activations for ONE image, shape `(channels, h, w)`.
        class_weights: Classifier weights of the explained class, shape `(channels,)`.
        output_size: `(width, height)` of the returned heatmap.

    Returns:
        `float32` array of shape `(height, width)`.
    """
    channels, h, w = features.shape
    if class_weights.shape != (channels,):
        raise ValueError(f"Expected {channels} class weights, got shape {class_weights.shape}.")

    alpha = class_weights / float(h * w)                        # gradients, averaged over space
    cam = np.maximum(np.tensordot(alpha, features, axes=1), 0)  # ReLU(sum_k alpha_k * A_k)

    cam_img = Image.fromarray(cam.astype(np.float32), mode="F").resize(output_size, Image.Resampling.BILINEAR)
    cam = np.asarray(cam_img, dtype=np.float32)
    cam_min, cam_max = float(cam.min()), float(cam.max())
    if cam_max - cam_min < 1e-8:
        return np.zeros_like(cam, dtype=np.float32)
    return (cam - cam_min) / (cam_max - cam_min)


def apply_jet_colormap(heatmap: np.ndarray) -> np.ndarray:
    """Map a heatmap in `[0, 1]` to RGB `uint8` colours (blue = low, red = high)."""
    h = np.clip(heatmap, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4.0 * h - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * h - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * h - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255.0).astype(np.uint8)


def render_gradcam_png(
    image: Image.Image,
    heatmap: np.ndarray,
    alpha: float = 0.45,
    size: tuple[int, int] = INPUT_SIZE,
) -> bytes:
    """Blend the coloured heatmap over the image and encode the result as PNG bytes."""
    base = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    if heatmap.shape != (size[1], size[0]):
        heatmap = np.asarray(
            Image.fromarray(heatmap.astype(np.float32), mode="F").resize(size, Image.Resampling.BILINEAR),
            dtype=np.float32,
        )
    colored = apply_jet_colormap(heatmap).astype(np.float32)
    blended = np.clip((1.0 - alpha) * base + alpha * colored, 0, 255).astype(np.uint8)

    buffer = io.BytesIO()
    Image.fromarray(blended, mode="RGB").save(buffer, format="PNG")
    return buffer.getvalue()
