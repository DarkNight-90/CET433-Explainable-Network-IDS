"""Inference integration boundary with a fail-closed default provider."""

from typing import NoReturn, Protocol
from uuid import UUID

from .features import UNSWFeatures
from .schemas import BinaryPrediction, ExplanationResult, ModelRegistration, MulticlassPrediction


class ModelUnavailable(Exception):
    pass


class InferenceProvider(Protocol):
    def available_models(self) -> tuple[ModelRegistration, ...]: ...
    def registered_model(self, model_id: UUID) -> ModelRegistration:
        """Return provenance and contract metadata for a registered model."""
        ...
    def is_ready(self, model_id: UUID) -> bool: ...
    def predict_binary(self, model_id: UUID, features: UNSWFeatures) -> BinaryPrediction: ...
    def predict_multiclass(self, model_id: UUID, features: UNSWFeatures) -> MulticlassPrediction: ...
    def predict_batch(self, model_id: UUID, features: list[UNSWFeatures], flow_ids: list[UUID] | None = None) -> list[BinaryPrediction | MulticlassPrediction]: ...
    def explain(self, model_id: UUID, prediction_id: UUID, features: UNSWFeatures, flow_id: UUID | None = None) -> ExplanationResult: ...


class UnavailableProvider:
    def available_models(self) -> tuple[ModelRegistration, ...]:
        return ()

    def is_ready(self, model_id: UUID) -> bool:
        return False

    def registered_model(self, model_id: UUID) -> NoReturn:
        raise ModelUnavailable

    def predict_binary(self, model_id: UUID, features: UNSWFeatures) -> NoReturn:
        raise ModelUnavailable

    def predict_multiclass(self, model_id: UUID, features: UNSWFeatures) -> NoReturn:
        raise ModelUnavailable

    def predict_batch(self, model_id: UUID, features: list[UNSWFeatures], flow_ids: list[UUID] | None = None) -> NoReturn:
        raise ModelUnavailable

    def explain(self, model_id: UUID, prediction_id: UUID, features: UNSWFeatures, flow_id: UUID | None = None) -> NoReturn:
        raise ModelUnavailable
