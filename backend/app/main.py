"""SkinWise AI API: FastAPI + ONNX Runtime, acne severity in 4 grades (ACNE04)."""

from contextlib import asynccontextmanager
import io
import time
from typing import AsyncIterator, Awaitable, Callable
from uuid import uuid4

from fastapi import Depends, FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.concurrency import run_in_threadpool
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
import onnxruntime as ort
from PIL import Image
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest

from backend.app import monitoring
from backend.app.inference import CLASS_NAMES, INPUT_SIZE, AcneClassifier
from backend.app.schemas import (
    ErrorResponse,
    FeedbackRequest,
    FeedbackResponse,
    HealthResponse,
    ModelMetadataResponse,
    PredictionResponse,
)

MODEL_NAME = "SkinWise-EfficientNetB0-ACNE04"
MODEL_ARCHITECTURE = "EfficientNet-B0"
IMAGE_FORMATS = {"JPEG", "PNG", "MPO"}   # MPO: JPEG variant written by some phones
GPU_PROVIDERS = {"CUDAExecutionProvider", "ROCMExecutionProvider", "DmlExecutionProvider"}
IMAGE_ERRORS = {
    status.HTTP_400_BAD_REQUEST: {"model": ErrorResponse},
    status.HTTP_503_SERVICE_UNAVAILABLE: {"model": ErrorResponse},
}


@asynccontextmanager
async def lifespan(application: FastAPI) -> AsyncIterator[None]:
    """Load the model once, when the API starts."""
    monitoring.configure_json_logging()
    application.state.classifier.refresh()
    yield


app = FastAPI(
    title="SkinWise AI Backend API",
    description="FastAPI + ONNX Runtime inference service for 4-class ACNE04 severity grading.",
    version="1.0.0",
    lifespan=lifespan,
)
app.state.classifier = AcneClassifier()
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


@app.middleware("http")
async def observe_requests(
    request: Request, call_next: Callable[[Request], Awaitable[Response]]
) -> Response:
    """Count and time every request, and log the failed ones as JSON."""
    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        return response
    finally:
        monitoring.record_request(request, status_code, time.perf_counter() - start)


# --------------------------------------------------------------------------- dependencies
def get_classifier(request: Request) -> AcneClassifier:
    """The classifier, reloaded if a new model was deployed."""
    classifier: AcneClassifier = request.app.state.classifier
    classifier.refresh()
    return classifier


async def read_image(file: UploadFile = File(..., description="JPEG or PNG face photo")) -> Image.Image:
    """Decode the uploaded file, or answer 400 if it is not a valid JPEG/PNG image."""
    content = await file.read()
    try:
        with Image.open(io.BytesIO(content)) as image:
            if image.format not in IMAGE_FORMATS:
                raise ValueError(f"format {image.format} is not supported")
            return image.convert("RGB")
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError) as exc:
        raise HTTPException(
            status.HTTP_400_BAD_REQUEST, f"Corrupt or unreadable image, only JPEG and PNG are accepted: {exc}"
        ) from exc


def require_model(classifier: AcneClassifier = Depends(get_classifier)) -> AcneClassifier:
    """The classifier, or 503 if no model is loaded."""
    if not classifier.is_loaded:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, "The model is not loaded yet.")
    return classifier


# --------------------------------------------------------------------------------- routes
@app.get("/health", response_model=HealthResponse, summary="Server, GPU and model status")
async def health(classifier: AcneClassifier = Depends(get_classifier)) -> HealthResponse:
    gpu = next((p for p in ort.get_available_providers() if p in GPU_PROVIDERS), None)
    return HealthResponse(
        status="healthy" if classifier.is_loaded else "degraded",
        model_loaded=classifier.is_loaded,
        model_version=classifier.version,
        onnx_model_path=str(classifier.path),
        gpu_available=gpu is not None,
        gpu_device=gpu.replace("ExecutionProvider", "") if gpu else None,
    )


@app.get("/model/metadata", response_model=ModelMetadataResponse, summary="Model name, scores and classes")
async def model_metadata(classifier: AcneClassifier = Depends(get_classifier)) -> ModelMetadataResponse:
    return ModelMetadataResponse(
        name=MODEL_NAME,
        version=classifier.version,
        architecture=MODEL_ARCHITECTURE,
        metrics=classifier.metrics,
        num_classes=len(CLASS_NAMES),
        classes=CLASS_NAMES,
        input_shape=[1, 3, *INPUT_SIZE],
    )


@app.post("/predict", response_model=PredictionResponse, responses=IMAGE_ERRORS, summary="Predict the grade")
async def predict(
    image: Image.Image = Depends(read_image), classifier: AcneClassifier = Depends(require_model)
) -> PredictionResponse:
    result = await run_in_threadpool(classifier.predict, image)
    prediction_id = uuid4().hex
    monitoring.record_prediction(prediction_id, image, result, classifier.version)
    return PredictionResponse(prediction_id=prediction_id, **result)


@app.post(
    "/predict/visualize",
    response_class=Response,
    responses={**IMAGE_ERRORS, status.HTTP_200_OK: {"content": {"image/png": {}}}},
    summary="Grad-CAM heatmap over the photo (PNG)",
)
async def predict_visualize(
    image: Image.Image = Depends(read_image), classifier: AcneClassifier = Depends(require_model)
) -> Response:
    try:
        png, predicted_class = await run_in_threadpool(classifier.explain, image)
    except RuntimeError as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from exc
    return Response(png, media_type="image/png", headers={"X-Predicted-Class": predicted_class})


@app.post(
    "/feedback",
    response_model=FeedbackResponse,
    responses={status.HTTP_404_NOT_FOUND: {"model": ErrorResponse}},
    summary="Send the true grade of an earlier prediction",
)
def feedback(body: FeedbackRequest) -> FeedbackResponse:
    """These labels are used to measure the model in production."""
    if not monitoring.prediction_exists(body.prediction_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown prediction_id.")
    monitoring.record_feedback(body.prediction_id, body.true_class_index)
    return FeedbackResponse(status="recorded")


@app.get("/metrics", include_in_schema=False)
def metrics(classifier: AcneClassifier = Depends(get_classifier)) -> Response:
    """Metrics in the Prometheus text format."""
    monitoring.MODEL_LOADED.set(classifier.is_loaded)
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
