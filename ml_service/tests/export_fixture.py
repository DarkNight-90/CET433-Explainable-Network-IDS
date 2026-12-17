"""Emit a measured hand-authored fixture for test-only browser network interception."""

import json
from uuid import uuid4

from ml_service.engine import global_importance
from ml_service.tests.test_worker import fixture_model, inputs

model = fixture_model()
rows = inputs()
prediction_id = uuid4()
outputs = model.predict(rows)
explanations = model.explain(rows, [prediction_id, uuid4()])
selected = outputs[0]
model_id = str(model.registration.id)
summary = {
    "id": str(prediction_id), "flow_id": str(selected.flow_id), "model_version_id": model_id,
    "service_model_id": model_id, "model_sha256": model.registration.artifact_sha256,
    "predicted_class": selected.predicted_class, "task": selected.task, "output_score": selected.attack_score,
    "attack_score": selected.attack_score, "decision_threshold": selected.decision_threshold,
    "model": model.registration.name, "version": model.registration.version,
    "provenance": "test_fixture", "explanation_available": True,
    "latency_ms": selected.latency_ms, "created_at": "2026-01-01T00:00:00Z",
}
print(json.dumps({"prediction": summary, "explanation": explanations[0].model_dump(mode="json"),
                  "global": {"sample_count": len(rows), "items": global_importance(explanations)},
                  "model": model.registration.model_dump(mode="json")}, allow_nan=False))
