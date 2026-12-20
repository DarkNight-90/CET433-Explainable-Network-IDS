"""Version-one routes. Operational resources remain closed until B03."""

from uuid import UUID

from fastapi import APIRouter, Request

from .providers import ModelUnavailable
from .schemas import (
    BinaryPrediction, ErrorResponse, ExplanationResult, Health, ModelReadiness, ModelRegistration,
    MulticlassPrediction, PredictionRequest,
)

router = APIRouter(prefix="/api/v1", responses={
    400: {"model": ErrorResponse}, 413: {"model": ErrorResponse}, 422: {"model": ErrorResponse},
    500: {"model": ErrorResponse}, 503: {"model": ErrorResponse},
})


@router.get("/health/live", tags=["health"])
def live() -> Health:
    return Health(status="live")


@router.get("/health/ready", tags=["health"])
def ready(request: Request) -> Health:
    request.app.state.readiness.check()
    return Health(status="ready")


@router.get("/models/{model_id}", tags=["models"])
def model_metadata(model_id: UUID, request: Request) -> ModelRegistration:
    return request.app.state.provider.registered_model(model_id)


@router.get("/models/{model_id}/readiness", tags=["models"])
def model_readiness(model_id: UUID, request: Request) -> ModelReadiness:
    if not request.app.state.provider.is_ready(model_id):
        raise ModelUnavailable
    return ModelReadiness(ready=True)


@router.post("/models/{model_id}/predict", tags=["models"])
def predict(model_id: UUID, payload: PredictionRequest, request: Request) -> BinaryPrediction | MulticlassPrediction:
    return request.app.state.inference.predict(model_id, payload)


@router.get("/models/{model_id}/predictions/{prediction_id}/explanation", tags=["models"])
def explain(model_id: UUID, prediction_id: UUID, request: Request) -> ExplanationResult:
    return request.app.state.inference.read_explanation(model_id, prediction_id, request.app.state.database)
