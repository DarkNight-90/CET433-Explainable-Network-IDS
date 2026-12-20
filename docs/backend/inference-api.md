# Inference API and analysis

Private worker endpoints run on internal port 8001. The public-to-local browser uses only the existing loopback dashboard proxy.

| Private endpoint | Contract |
|---|---|
| `GET /health/live` | Process live |
| `GET /health/ready` | Scientific runtime ready, including count of executable models |
| `GET /models` | Registered metadata, custody and verified availability |
| `GET /models/active` | Active executable model list |
| `POST /predict` | One flow UUID and a 42-field object, with model UUID |
| `POST /predict/batch` | Up to 100 unique flow UUIDs and feature objects |
| `POST /explain` | One flow, model UUID and persisted prediction UUID |
| `POST /explain/global` | Up to 32 rows from a specified cohort |

Every feature key is required in the typed object. Valid missing measurements use JSON null. Extra fields, including truth targets and source-row IDs, are rejected. Feature values follow the strict numeric or categorical types and canonical projection order. Scores must be finite and form a valid probability vector, and Binary Attack identity is found from `classes_`. In multiclass mode the attack score is 1 minus the Normal probability and the predicted class is the class with the highest score. Reported latency is average worker compute including feature preparation and prediction for that request, in milliseconds per row.

| Dashboard API under `/api/v1` | Contract |
|---|---|
| `GET /model-inventory` | Registered worker model metadata |
| `POST /models/{id}/predict` | Stateless typed feature scoring |
| `POST /models/{id}/predict-batch` | Store single or selected flow predictions from `flow_ids` |
| `POST /models/{id}/analyze-import/{batch_id}?offset=0` | Store one window of up to 100 imported rows and return the next offset |
| `GET /predictions` | Page stored predictions |
| `GET /predictions/{id}/explanation-view` | Stored evidence and validated matching saved-cohort importance |
| `POST /models/{id}/predictions/{prediction_id}/explanation` | Generate and store validated explanation |
| `GET /models/{id}/predictions/{prediction_id}/explanation` | Retrieve saved explanation for a matching active model |

Each scoring window is atomic. A failed prediction, timeout, or rejected model response writes no alerts or predictions for that window. Earlier successful windows remain available if a later window fails. Repeating analysis reuses results by stable flow, model, digest and decision policy identity, with per-key PostgreSQL locks for overlapping requests. The browser reports completed work and can safely retry. Results preserve model-version identity, artifact digest, score, classification, registered threshold where applicable, timing and explanation availability.

`503 MODEL_UNAVAILABLE` is returned for a qualified worker with no matching activated model. An unreachable worker reports `503 ML_SERVICE_UNAVAILABLE`; the deadline reports `504 ML_SERVICE_TIMEOUT`. Unsupported explanation families return `422 EXPLANATION_UNSUPPORTED`. Dashboard counts separate stored predictions, predicted attacks, normal predictions, synthetic scenarios, and model-generated alerts. Labeled binary decision rates use the corresponding observed denominators and are absent when those denominators are zero.
