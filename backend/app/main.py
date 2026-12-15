"""FastAPI & ONNX Runtime backend for SkinWise AI (ACNE04 4-class classification)."""

from contextlib import asynccontextmanager
import hashlib
import io
import logging
import os
from pathlib import Path
import time
from typing import AsyncIterator, Awaitable, Callable, Dict, List, Optional, Set
from uuid import uuid4

from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import numpy as np
import onnxruntime as ort
from PIL import Image, UnidentifiedImageError
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.app import monitoring
from backend.app.inference import compute_gradcam, load_classifier_weights, render_gradcam_png
from backend.app.schemas import (
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelMetadataResponse,
    PredictionResponse,
)

logger = logging.getLogger(__name__)

# Model & preprocessing constants
MODEL_ARCHITECTURE: str = "EfficientNet-B0"
CLASS_NAMES: List[str] = [
    "Mild (Level 0)",
    "Moderate (Level 1)",
    "Severe (Level 2)",
    "Very Severe (Level 3)",
]
INPUT_SIZE: tuple[int, int] = (224, 224)
IMAGENET_MEAN: np.ndarray = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD: np.ndarray = np.array([0.229, 0.224, 0.225], dtype=np.float32)

ALLOWED_CONTENT_TYPES: Set[str] = {"image/jpeg", "image/jpg", "image/png"}
ALLOWED_EXTENSIONS: Set[str] = {".jpg", ".jpeg", ".png"}
ALLOWED_PIL_FORMATS: Set[str] = {"JPEG", "PNG", "MPO"}

CANDIDATE_ONNX_PATHS: tuple[str, ...] = (
    "backend/app/best_model.onnx",
    "models/best_model.onnx",
)


def resolve_default_onnx_path() -> str:
    """Resolve the active ONNX model path, prioritizing `ONNX_MODEL_PATH` and `backend/app/best_model.onnx`."""
    env_path = os.getenv("ONNX_MODEL_PATH")
    if env_path and Path(env_path).is_file():
        return env_path
    for candidate in CANDIDATE_ONNX_PATHS:
        if Path(candidate).is_file():
            return candidate
    return env_path or "backend/app/best_model.onnx"


DEFAULT_ONNX_PATH: str = resolve_default_onnx_path()

_GPU_PROVIDERS = frozenset(
    ["CUDAExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider"]
)


def detect_gpu() -> tuple[bool, Optional[str]]:
    """Return (gpu_available, device_name) based on ONNX Runtime available providers."""
    available = set(ort.get_available_providers())
    gpu_available = bool(available & _GPU_PROVIDERS)
    device_name: Optional[str] = None
    if gpu_available:
        try:
            import torch  # optional — only present in training env
            if torch.cuda.is_available():
                device_name = torch.cuda.get_device_name(0)
        except Exception:
            pass
        if device_name is None:
            # Identify the active GPU provider as a fallback label
            active = next(iter(available & _GPU_PROVIDERS))
            device_name = active.replace("ExecutionProvider", "")
    return gpu_available, device_name


def load_onnx_session(model_path: str | Path) -> Optional[ort.InferenceSession]:
    """Load an ONNX Runtime InferenceSession if the model file exists on disk."""
    path = Path(model_path)
    if not path.is_file():
        logger.warning(
            "ONNX model file not found at '%s'. /predict will return 503 until loaded.",
            path,
        )
        return None

    try:
        session = ort.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
        )
        logger.info("Successfully loaded ONNX Runtime session from '%s'.", path)
        return session
    except Exception as exc:  # pragma: no cover - defensive logging
        logger.error("Failed to initialize ONNX Runtime session from '%s': %s", path, exc)
        return None


def load_model_into_state(application: FastAPI, model_path: str | Path) -> None:
    """Load a model, its Grad-CAM weights and its version. Keep the current model if loading fails."""
    path = Path(model_path)
    mtime = path.stat().st_mtime_ns if path.is_file() else None
    session = load_onnx_session(path)
    if session is not None:
        application.state.classifier_weights = load_classifier_weights(path)
        application.state.model_version = hashlib.sha256(path.read_bytes()).hexdigest()[:12]
        application.state.ort_session = session
        application.state.onnx_model_path = str(path)
    # Remember the file that was tried, so a broken file is not reloaded on every request
    application.state.model_mtime = mtime


def refresh_model(application: FastAPI) -> None:
    """Load the model when it appears, and reload it when the deployed file changes.

    This is how a promotion or a rollback (src.deployment.serving) reaches a running API.
    """
    state = application.state
    if state.ort_session is not None and state.model_mtime is None:
        return  # session injected by a test
    path = Path(state.onnx_model_path)
    env_path = os.getenv("ONNX_MODEL_PATH")
    if env_path and Path(env_path).is_file():
        path = Path(env_path)
    if not path.is_file():
        return
    if str(path) != state.onnx_model_path or path.stat().st_mtime_ns != state.model_mtime:
        load_model_into_state(application, path)


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Manage startup and shutdown lifecycle for the ONNX Runtime session."""
    monitoring.configure_json_logging()
    refresh_model(application)
    yield
    application.state.ort_session = None
    application.state.classifier_weights = None
    application.state.model_mtime = None


app = FastAPI(
    title="SkinWise AI Backend API",
    description="FastAPI + ONNX Runtime inference service for 4-class ACNE04 severity grading.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize default state attributes for test environments that bypass lifespan
app.state.onnx_model_path = DEFAULT_ONNX_PATH
app.state.ort_session = None
app.state.classifier_weights = None
app.state.model_version = None
app.state.model_mtime = None


@app.middleware("http")
async def observe_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Count and time every request, and log server errors as JSON."""
    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    except Exception:
        monitoring.logger.exception("Unhandled error", extra={"fields": {"path": request.url.path}})
        raise
    finally:
        # Use the route template, not the raw URL, so unknown paths cannot create new label values
        route = getattr(request.scope.get("route"), "path", "unmatched")
        duration = time.perf_counter() - start
        monitoring.HTTP_REQUESTS.labels(request.method, route, str(status_code)).inc()
        monitoring.HTTP_LATENCY.labels(route).observe(duration)
        if status_code >= 400:
            monitoring.logger.warning(
                "Request failed",
                extra={"fields": {
                    "method": request.method, "route": route,
                    "status": status_code, "duration_ms": round(duration * 1000, 2),
                }},
            )


def get_session_or_503(request: Request) -> ort.InferenceSession:
    """Return the loaded ONNX session (loading it lazily), or raise HTTP 503 if the model is missing."""
    refresh_model(request.app)
    session: Optional[ort.InferenceSession] = request.app.state.ort_session
    onnx_path = request.app.state.onnx_model_path

    if session is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                f"ONNX Runtime model is not loaded. Expected model at '{onnx_path}'. "
                "Export models/best_model.pth to ONNX first."
            ),
        )
    return session


async def validate_and_decode_image(file: UploadFile) -> Image.Image:
    """Validate that an uploaded file is a valid JPEG/PNG image and decode to RGB PIL Image.

    Raises:
        HTTPException(400): If the MIME type, file extension, or image payload is invalid.
    """
    content_type = (file.content_type or "").lower().strip()
    filename = (file.filename or "").lower().strip()
    ext = Path(filename).suffix if filename else ""

    # Validate MIME type or file extension
    type_ok = content_type in ALLOWED_CONTENT_TYPES
    ext_ok = ext in ALLOWED_EXTENSIONS
    if not (type_ok or ext_ok):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unsupported file type (content_type='{file.content_type}', "
                f"filename='{file.filename}'). Only JPEG and PNG images are accepted."
            ),
        )

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty.",
        )

    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            img_format = (img.format or "").upper()
            if img_format not in ALLOWED_PIL_FORMATS:
                raise HTTPException(
                    status_code=status.HTTP_400_BAD_REQUEST,
                    detail=f"Invalid image format '{img_format}'. Expected JPEG or PNG.",
                )
            img.load()
            return img.convert("RGB")
    except HTTPException:
        raise
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Corrupt or unreadable image file: {exc}",
        ) from exc


def preprocess_image(image: Image.Image) -> np.ndarray:
    """Resize PIL RGB image to 224x224 and apply ImageNet normalization for ONNX Runtime.

    Returns:
        NumPy float32 tensor of shape `(1, 3, 224, 224)` in NCHW layout.
    """
    resized = image.resize(INPUT_SIZE, Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0  # Shape: (224, 224, 3)
    normalized = (arr - IMAGENET_MEAN) / IMAGENET_STD
    chw = np.transpose(normalized, (2, 0, 1))  # Shape: (3, 224, 224)
    nchw = np.expand_dims(chw, axis=0)  # Shape: (1, 3, 224, 224)
    return np.ascontiguousarray(nchw, dtype=np.float32)


def compute_softmax(logits: np.ndarray) -> np.ndarray:
    """Compute numerically stable softmax probabilities from 1D or 2D logits."""
    flat = np.asarray(logits, dtype=np.float64).reshape(-1)
    shifted = flat - np.max(flat)
    exp_scores = np.exp(shifted)
    probs = exp_scores / np.sum(exp_scores)
    return probs.astype(np.float64)


@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check and ONNX model status",
)
async def health_check(request: Request) -> HealthResponse:
    """Return API health status and whether the ONNX model is loaded in memory."""
    refresh_model(request.app)
    session = request.app.state.ort_session
    onnx_path = request.app.state.onnx_model_path

    is_loaded = session is not None
    gpu_available, gpu_device = detect_gpu()
    return HealthResponse(
        status="healthy" if is_loaded else "degraded",
        model_loaded=is_loaded,
        onnx_model_path=str(onnx_path),
        gpu_available=gpu_available,
        gpu_device=gpu_device,
        model_version=request.app.state.model_version,
    )


@app.get(
    "/model/metadata",
    response_model=ModelMetadataResponse,
    summary="Retrieve model architecture and class metadata",
)
async def get_model_metadata() -> ModelMetadataResponse:
    """Return the model architecture ('EfficientNet-B0') and the 4 ACNE04 class names."""
    return ModelMetadataResponse(
        architecture=MODEL_ARCHITECTURE,
        num_classes=len(CLASS_NAMES),
        classes=CLASS_NAMES,
        input_shape=[1, 3, INPUT_SIZE[0], INPUT_SIZE[1]],
    )


@app.post(
    "/predict",
    response_model=PredictionResponse,
    responses={
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Run ONNX Runtime acne severity inference on an uploaded JPEG/PNG image",
)
async def predict(
    request: Request,
    file: UploadFile = File(..., description="JPEG or PNG facial skin image"),
) -> PredictionResponse:
    """Validate uploaded image, preprocess to 224x224 with ImageNet norm, and run ONNX inference."""
    pil_image = await validate_and_decode_image(file)
    input_tensor = preprocess_image(pil_image)

    session = get_session_or_503(request)
    input_name: str = session.get_inputs()[0].name
    start_time = time.perf_counter()
    ort_outputs = session.run(None, {input_name: input_tensor})
    latency_ms = (time.perf_counter() - start_time) * 1000.0

    logits = np.asarray(ort_outputs[0])
    probs = compute_softmax(logits)

    if probs.shape[0] != len(CLASS_NAMES):
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=(
                f"Model output dimension ({probs.shape[0]}) does not match "
                f"expected number of classes ({len(CLASS_NAMES)})."
            ),
        )

    pred_idx = int(np.argmax(probs))
    pred_class = CLASS_NAMES[pred_idx]
    confidence = round(float(probs[pred_idx]), 6)
    prob_dict: Dict[str, float] = {
        class_name: round(float(prob), 6)
        for class_name, prob in zip(CLASS_NAMES, probs)
    }

    prediction_id = uuid4().hex
    monitoring.record_prediction(
        prediction_id=prediction_id,
        image=pil_image,
        class_index=pred_idx,
        class_name=pred_class,
        confidence=confidence,
        latency_ms=round(latency_ms, 3),
        model_version=request.app.state.model_version,
    )

    return PredictionResponse(
        prediction_id=prediction_id,
        predicted_class=pred_class,
        predicted_class_index=pred_idx,
        confidence=confidence,
        latency_ms=round(latency_ms, 3),
        probabilities=prob_dict,
    )


@app.post(
    "/feedback",
    response_model=FeedbackResponse,
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    summary="Send the true grade of an earlier prediction",
)
def feedback(body: FeedbackRequest) -> FeedbackResponse:
    """Store the confirmed grade. These labels are used to measure the model in production."""
    if not monitoring.prediction_exists(body.prediction_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Unknown prediction_id.")
    monitoring.record_feedback(body.prediction_id, body.true_class_index)
    return FeedbackResponse(status="recorded")


@app.get("/metrics", include_in_schema=False)
def prometheus_metrics(request: Request) -> Response:
    """Metrics in the Prometheus text format."""
    refresh_model(request.app)
    monitoring.MODEL_LOADED.set(1 if request.app.state.ort_session is not None else 0)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post(
    "/predict/visualize",
    responses={
        status.HTTP_200_OK: {
            "content": {"image/png": {}},
            "description": "Grad-CAM heatmap overlay returned as a PNG image.",
        },
        status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
        status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
    },
    summary="Generate a Grad-CAM heatmap overlay PNG for an uploaded JPEG/PNG image",
)
async def predict_visualize(
    request: Request,
    file: UploadFile = File(..., description="JPEG or PNG facial skin image"),
) -> Response:
    """Return the Grad-CAM heatmap of the predicted class, blended over the image, as `image/png`.

    Grad-CAM is computed with ONNX Runtime + NumPy only (no PyTorch): the ONNX model returns
    the last conv feature maps as a second output, and the class weights come from its final layer.
    """
    pil_image = await validate_and_decode_image(file)
    session = get_session_or_503(request)

    outputs = session.run(None, {session.get_inputs()[0].name: preprocess_image(pil_image)})
    if len(outputs) < 2:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "The loaded ONNX model has no 'features' output, so Grad-CAM cannot be computed. "
                "Re-export it with src.models.train.export_model_to_onnx."
            ),
        )
    logits, features = np.asarray(outputs[0]), np.asarray(outputs[1])

    weights = getattr(request.app.state, "classifier_weights", None)
    if weights is None:
        onnx_path = getattr(request.app.state, "onnx_model_path", DEFAULT_ONNX_PATH)
        weights = load_classifier_weights(onnx_path) if Path(onnx_path).is_file() else None
        request.app.state.classifier_weights = weights
    if weights is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Classifier weights could not be read from the ONNX model.",
        )

    pred_idx = int(np.argmax(logits.reshape(-1)))
    heatmap = compute_gradcam(features[0], weights[pred_idx])
    png_bytes = render_gradcam_png(pil_image, heatmap)
    return Response(
        content=png_bytes,
        media_type="image/png",
        headers={"X-Predicted-Class": CLASS_NAMES[pred_idx]},
    )
