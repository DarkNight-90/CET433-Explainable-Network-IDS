"""Infrastructure and inference use cases."""

import logging
import math
from uuid import UUID

from sqlalchemy.exc import SQLAlchemyError

from .db import SCHEMA_HEAD, Database
from .providers import InferenceProvider, ModelUnavailable
from .repositories import HealthRepository
from .schemas import BinaryPrediction, MulticlassPrediction, PredictionRequest

logger = logging.getLogger("cet433")


class DatabaseUnavailable(Exception):
    pass


class ReadinessService:
    def __init__(self, database: Database):
        self.database = database

    def check(self) -> None:
        try:
            with self.database.transaction() as session:
                if HealthRepository(session).schema_revisions() == {SCHEMA_HEAD}:
                    return
        except SQLAlchemyError as exc:
            logger.warning("database_check_failed", extra={"error_type": type(exc).__name__})
        raise DatabaseUnavailable


class InferenceService:
    def __init__(self, provider: InferenceProvider):
        self.provider = provider

    def predict(self, model_id: UUID, request: PredictionRequest) -> BinaryPrediction | MulticlassPrediction:
        if not self.provider.is_ready(model_id):
            raise ModelUnavailable
        if request.task == "binary":
            return self.provider.predict_binary(model_id, request.features)
        return self.provider.predict_multiclass(model_id, request.features)

    def predict_batch(self, model_id: UUID, flow_ids: list[UUID], database: Database, request_id: UUID):
        """Persist only results from a configured provider after checking model and flow provenance."""
        from uuid import NAMESPACE_URL, uuid5

        from sqlalchemy import select, text

        from .demo_errors import OperationError
        from .demo_store import log
        from .features import ATTACK_FAMILIES, FEATURE_COLUMNS, UNSWFeatures
        from .models import Alert, ModelVersion, NetworkFlow, Prediction

        if not self.provider.is_ready(model_id):
            raise ModelUnavailable
        if len(set(flow_ids)) != len(flow_ids):
            raise OperationError(422, "DUPLICATE_FLOW", "Each flow may occur once per request.")
        model = self.provider.registered_model(model_id)
        with database.transaction() as session:
            registered = session.scalar(select(ModelVersion).where(ModelVersion.name == model.name,
                ModelVersion.version == model.version, ModelVersion.task == model.task))
            if (registered is None or registered.status == "retired" or model.id != model_id
                    or (registered.artifact_sha256, registered.task, registered.version) != (
                        model.artifact_sha256, model.task, model.version,
                    )):
                raise ModelUnavailable
            rows = {row.id: row for row in session.scalars(
                select(NetworkFlow).join(NetworkFlow.batch).where(NetworkFlow.id.in_(flow_ids))
            )}
            if len(rows) != len(flow_ids):
                raise OperationError(404, "NOT_FOUND", "One or more flows were not found.")
            ordered = [rows[key] for key in flow_ids]
            keys = {flow.id: uuid5(NAMESPACE_URL,
                    f"cet433:prediction:v1:{registered.id}:{model.artifact_sha256}:{model.decision_threshold}:{flow.id}")
                    for flow in ordered}
            # A consistent lock order serializes overlapping analysis requests without blocking unrelated flows.
            for key in sorted(keys.values()):
                session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"), {"key": str(key)})
            records = {row.flow_id: row for row in session.scalars(
                select(Prediction).where(Prediction.prediction_key.in_(keys.values()))
            )}
            pending = [row for row in ordered if row.id not in records]
            features = [UNSWFeatures.model_validate({name: getattr(row, name) for name in FEATURE_COLUMNS})
                        for row in pending]
            results = self.provider.predict_batch(model_id, features, [row.id for row in pending]) if pending else []
            if len(results) != len(pending):
                raise OperationError(502, "MODEL_OUTPUT_INVALID", "Model output failed validation.")
            for flow, result in zip(pending, results, strict=True):
                if result.model != model or result.task != model.task or result.flow_id not in (None, flow.id):
                    raise OperationError(502, "MODEL_OUTPUT_INVALID", "Model output failed validation.")
                if isinstance(result, BinaryPrediction):
                    score, threshold, scores = result.attack_score, result.decision_threshold, None
                    if model.decision_threshold is not None and threshold != model.decision_threshold:
                        raise OperationError(502, "MODEL_OUTPUT_INVALID", "Model threshold does not match its registration.")
                    expected = "Attack" if score >= threshold else "Normal"
                else:
                    scores, threshold = result.class_scores, None
                    if (not scores or set(scores) - set(ATTACK_FAMILIES)
                            or any(value < 0 or value > 1 for value in scores.values())
                            or abs(sum(scores.values()) - 1.0) > 1e-6):
                        raise OperationError(502, "MODEL_OUTPUT_INVALID", "Model output failed validation.")
                    expected = max(scores, key=scores.__getitem__)
                    score = scores[expected]
                if result.predicted_class != expected:
                    raise OperationError(502, "MODEL_OUTPUT_INVALID", "Model output failed validation.")
                prediction = Prediction(
                    prediction_key=keys[flow.id], flow_id=flow.id, batch_id=flow.batch_id, model_version_id=registered.id,
                    task=model.task, model_sha256=model.artifact_sha256, predicted_class=expected, output_score=score,
                    decision_threshold=threshold, class_scores=scores, inference_details={
                        "service_model_id": str(model.id), "model": model.name, "version": model.version,
                        "provenance": result.provenance, "latency_ms": result.latency_ms,
                        "attack_score": result.attack_score, "explanation_available": result.explanation_available,
                    },
                )
                session.add(prediction)
                if expected != "Normal":
                    session.add(Alert(prediction=prediction, title=f"Model alert · {expected}", severity="medium"))
                records[flow.id] = prediction
            session.flush()
            if pending:
                log(session, request_id, "inference.batch_completed", "model", registered.id, flows=len(pending))
            return {"items": [prediction_view(records[row.id]) for row in ordered],
                    "created": len(pending), "reused": len(ordered) - len(pending)}

    def explain_prediction(self, model_id: UUID, prediction_id: UUID, database: Database):
        from sqlalchemy import select, text

        from .demo_errors import OperationError
        from .demo_store import item
        from .features import FEATURE_COLUMNS, UNSWFeatures
        from .models import Explanation, Prediction

        if not self.provider.is_ready(model_id):
            raise ModelUnavailable
        with database.transaction() as session:
            # Serialize competing explanation writes without requiring UPDATE rights
            # on immutable prediction rows for the application database role.
            session.execute(text("SELECT pg_advisory_xact_lock(hashtextextended(:key, 0))"),
                            {"key": f"cet433:explanation:v1:{prediction_id}"})
            prediction = item(session, Prediction, prediction_id)
            if (prediction.inference_details.get("service_model_id", str(prediction.model_version_id)) != str(model_id)
                    or self.provider.registered_model(model_id).artifact_sha256 != prediction.model_sha256):
                raise OperationError(404, "NOT_FOUND", "The prediction does not belong to this model version.")
            features = UNSWFeatures.model_validate(
                {name: getattr(prediction.flow, name) for name in FEATURE_COLUMNS},
            )
            result = self.provider.explain(model_id, prediction_id, features, prediction.flow_id)
            target = "Attack" if prediction.task == "binary" else prediction.predicted_class
            if result.prediction_id != prediction_id or result.target_class != target:
                raise OperationError(502, "MODEL_OUTPUT_INVALID", "Explanation output failed validation.")
            reference = result.output_value
            if reference is not None:
                if result.output_space == "raw_margin":
                    probability = 1 / (1 + math.exp(-reference)) if reference >= 0 else math.exp(reference) / (1 + math.exp(reference))
                else:
                    probability = reference
                if not math.isclose(probability, prediction.output_score, abs_tol=1e-6, rel_tol=1e-5):
                    raise OperationError(502, "EXPLANATION_NOT_ADDITIVE", "The explanation does not match the stored score.")
            existing = session.scalar(select(Explanation).where(
                Explanation.prediction_id == prediction_id, Explanation.method == result.method,
                Explanation.explainer_version == result.version, Explanation.background_sha256 == result.background_sha256,
            ))
            if existing:
                return {
                    "prediction_id": prediction_id, "method": existing.method, "version": existing.explainer_version,
                    "background_sha256": existing.background_sha256, "target_class": existing.target_class,
                    "attributions": existing.attributions, **existing.attribution_details,
                }
            session.add(Explanation(prediction_id=prediction_id, method=result.method, explainer_version=result.version,
                                    background_sha256=result.background_sha256, target_class=result.target_class,
                                    attributions=[entry.model_dump() for entry in result.attributions],
                                    attribution_details=result.model_dump(include={"base_value", "output_value",
                                                                                   "output_space", "additivity_error"})))
            return result

    def read_explanation(self, model_id: UUID, prediction_id: UUID, database: Database):
        from sqlalchemy import select

        from .demo_errors import OperationError
        from .demo_store import item
        from .models import Explanation, Prediction

        if not self.provider.is_ready(model_id):
            raise ModelUnavailable
        with database.transaction() as session:
            prediction = item(session, Prediction, prediction_id)
            if prediction.inference_details.get("service_model_id", str(prediction.model_version_id)) != str(model_id):
                raise OperationError(404, "NOT_FOUND", "The explanation was not found.")
            existing = session.scalar(select(Explanation).where(Explanation.prediction_id == prediction_id)
                                      .order_by(Explanation.created_at.desc(), Explanation.id.desc()).limit(1))
            if existing is None:
                raise OperationError(404, "NOT_FOUND", "The explanation was not found.")
            return {
                "prediction_id": prediction_id, "method": existing.method, "version": existing.explainer_version,
                "background_sha256": existing.background_sha256, "target_class": existing.target_class,
                "attributions": existing.attributions, **existing.attribution_details,
            }


def prediction_view(row):
    from .demo_store import fields
    return fields(row, "flow_id", "model_version_id", "model_sha256", "task", "predicted_class",
                  "output_score", "decision_threshold", "class_scores") | row.inference_details
