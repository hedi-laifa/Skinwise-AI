"""Strict Pydantic v2 response schemas for the SkinWise AI FastAPI backend."""

from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, ConfigDict, Field


class HealthResponse(BaseModel):
    """Response schema for GET /health."""

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "status": "healthy",
                "model_loaded": True,
                "onnx_model_path": "backend/app/model.onnx",
                "gpu_available": False,
                "gpu_device": None,
            }
        },
    )

    status: Literal["healthy", "degraded"] = Field(
        ...,
        description="Overall operational status of the API service.",
    )
    model_loaded: bool = Field(
        ...,
        description="Whether the ONNX Runtime InferenceSession is loaded and ready.",
    )
    onnx_model_path: str = Field(
        ...,
        description="Configured filesystem path to the ONNX model artifact.",
    )
    gpu_available: bool = Field(
        ...,
        description="Whether a CUDA/ROCm/DirectML GPU execution provider is available to ONNX Runtime.",
    )
    gpu_device: Optional[str] = Field(
        default=None,
        description="GPU device name (e.g. 'NVIDIA GeForce RTX 3080') when available, else null.",
    )
    model_version: Optional[str] = Field(
        default=None,
        description="First 12 characters of the SHA-256 of the loaded ONNX file.",
    )


class ModelMetrics(BaseModel):
    """Scores of the loaded model on photos never used for training."""

    split: str = Field(..., description="Photos used to compute the scores.")
    n_samples: int = Field(..., ge=1)
    accuracy: float = Field(..., ge=0, le=1)
    macro_f1: float = Field(..., ge=0, le=1)


class ModelMetadataResponse(BaseModel):
    """Response schema for GET /model/metadata."""

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "name": "SkinWise-EfficientNetB0-ACNE04",
                "version": "490e5dece2cf",
                "architecture": "EfficientNet-B0",
                "metrics": {"split": "test", "n_samples": 209, "accuracy": 0.7703, "macro_f1": 0.7292},
                "num_classes": 4,
                "classes": [
                    "Mild (Level 0)",
                    "Moderate (Level 1)",
                    "Severe (Level 2)",
                    "Very Severe (Level 3)",
                ],
                "input_shape": [1, 3, 224, 224],
            }
        },
    )

    name: str = Field(..., description="Name of the model in the MLflow Model Registry.")
    version: Optional[str] = Field(default=None, description="Same value as model_version in /health.")
    metrics: Optional[ModelMetrics] = Field(default=None, description="Scores of the loaded model.")
    architecture: str = Field(
        default="EfficientNet-B0",
        description="Backbone neural network architecture name.",
    )
    num_classes: int = Field(
        default=4,
        ge=1,
        description="Total number of target acne severity classes.",
    )
    classes: List[str] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Ordered list of the 4 ACNE04 severity class names.",
    )
    input_shape: List[int] = Field(
        default=[1, 3, 224, 224],
        description="Expected NCHW input tensor shape for ONNX inference.",
    )


class PredictionResponse(BaseModel):
    """Response schema for POST /predict."""

    model_config = ConfigDict(
        protected_namespaces=(),
        json_schema_extra={
            "example": {
                "prediction_id": "3f2b8c0e6f5d4c0c9a1b7d5e2f4a6b8c",
                "predicted_class": "Moderate (Level 1)",
                "predicted_class_index": 1,
                "confidence": 0.7842,
                "latency_ms": 14.32,
                "probabilities": {
                    "Mild (Level 0)": 0.1021,
                    "Moderate (Level 1)": 0.7842,
                    "Severe (Level 2)": 0.0894,
                    "Very Severe (Level 3)": 0.0243,
                },
            }
        },
    )

    prediction_id: str = Field(
        ...,
        description="Identifier to use with POST /feedback.",
    )
    predicted_class: str = Field(
        ...,
        description="Human-readable name of the highest-probability severity class.",
    )
    predicted_class_index: int = Field(
        ...,
        ge=0,
        le=3,
        description="Integer index (0-3) of the predicted severity class.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Softmax probability of the top predicted class.",
    )
    latency_ms: float = Field(
        ...,
        ge=0.0,
        description="ONNX Runtime inference execution latency in milliseconds.",
    )
    probabilities: Dict[str, float] = Field(
        ...,
        description="Mapping of each of the 4 class names to its softmax probability.",
    )


class FeedbackRequest(BaseModel):
    """Request schema for POST /feedback."""

    prediction_id: str = Field(
        ..., pattern="^[0-9a-f]{32}$", description="Value returned by POST /predict."
    )
    true_class_index: int = Field(..., ge=0, le=3, description="Confirmed grade (0-3).")


class FeedbackResponse(BaseModel):
    """Response schema for POST /feedback."""

    status: Literal["recorded"]


class ErrorResponse(BaseModel):
    """Standardized error response schema."""

    detail: str = Field(..., description="Human-readable error explanation.")
