"""Wire types shared by routes and inference providers."""

from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, FiniteFloat

from .features import FEATURE_SCHEMA, UNSWFeatures


class ErrorDetail(BaseModel):
    code: str
    message: str
    request_id: UUID


class ErrorResponse(BaseModel):
    error: ErrorDetail


class Health(BaseModel):
    status: Literal["live", "ready"]


class PredictionRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    task: Literal["binary", "multiclass"]
    features: UNSWFeatures


class ModelRegistration(BaseModel):
    id: UUID
    name: str = Field(min_length=1, max_length=120)
    version: str = Field(min_length=1, max_length=80)
    task: Literal["binary", "multiclass"]
    artifact_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    decision_threshold: float | None = Field(default=None, ge=0, le=1)
    feature_schema: Literal["unsw-nb15-42-v1"] = FEATURE_SCHEMA


class ModelReadiness(BaseModel):
    ready: bool


class PredictionProvenance(BaseModel):
    flow_id: UUID | None = None
    latency_ms: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    provenance: Literal["verified_historical", "trusted_model", "test_fixture"] | None = None
    explanation_available: bool = False


class BinaryPrediction(PredictionProvenance):
    task: Literal["binary"] = "binary"
    model: ModelRegistration
    predicted_class: Literal["Attack", "Normal"]
    attack_score: float = Field(ge=0, le=1)
    decision_threshold: float = Field(ge=0, le=1)


class MulticlassPrediction(PredictionProvenance):
    task: Literal["multiclass"] = "multiclass"
    model: ModelRegistration
    predicted_class: str
    class_scores: dict[str, FiniteFloat]
    attack_score: float | None = Field(default=None, ge=0, le=1)


class Attribution(BaseModel):
    feature: str
    contribution: FiniteFloat
    original_feature: str | None = None


class ExplanationResult(BaseModel):
    prediction_id: UUID
    method: str
    version: str
    target_class: str
    background_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    attributions: list[Attribution]
    output_space: Literal["probability", "raw_margin"] | None = None
    base_value: FiniteFloat | None = None
    output_value: FiniteFloat | None = None
    additivity_error: FiniteFloat | None = None


class NativeRegistration(BaseModel):
    """Reviewed native LightGBM deployment descriptor. No serialized Python objects."""

    model_config = ConfigDict(extra="forbid")
    model: ModelRegistration
    format: Literal["lightgbm-native-v4"]
    preprocessing: Literal["unsw-ordered-native-categories-v1"]
    categories: dict[str, list[str]]
    class_order: list[str]
    dataset_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    split_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    validation_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    training_code_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
