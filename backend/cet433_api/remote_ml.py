"""Private worker client. No model deserialization occurs in this process."""

import json
from socket import timeout
from urllib.error import HTTPError, URLError
from urllib.request import HTTPRedirectHandler, ProxyHandler, Request, build_opener
from uuid import UUID, uuid4

from pydantic import TypeAdapter, ValidationError

from .demo_errors import OperationError
from .http import request_context
from .providers import ModelUnavailable
from .schemas import BinaryPrediction, ExplanationResult, ModelRegistration, MulticlassPrediction

PREDICTIONS = TypeAdapter(list[BinaryPrediction | MulticlassPrediction])
ACTIVE = TypeAdapter(list[ModelRegistration])


class NoRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class RemoteProvider:
    def __init__(self, url: str, timeout_sec: float):
        self.url = url.rstrip("/")
        self.timeout_sec = timeout_sec
        self.opener = build_opener(ProxyHandler({}), NoRedirect())

    def call(self, path: str, body=None):
        payload = json.dumps(body, allow_nan=False).encode() if body is not None else None
        headers = {"Content-Type": "application/json"}
        if correlation := request_context.get():
            headers["X-Request-ID"] = correlation
        request = Request(self.url + path, data=payload, headers=headers)
        try:
            with self.opener.open(request, timeout=self.timeout_sec) as response:
                blob = response.read(2_000_001)
                if len(blob) > 2_000_000:
                    raise ValueError("oversized")
                return json.loads(blob)
        except HTTPError as exc:
            try:
                code = json.loads(exc.read(4096))["error"]["code"]
            except (ValueError, KeyError, TypeError):
                code = None
            finally:
                exc.close()
            if exc.code == 503 and code == "MODEL_UNAVAILABLE":
                raise ModelUnavailable from exc
            if exc.code == 422 and code == "EXPLANATION_UNSUPPORTED":
                raise OperationError(422, code, "This model does not support the selected explanation.") from exc
            if exc.code == 502:
                raise OperationError(502, "MODEL_OUTPUT_INVALID", "The worker rejected model output.") from exc
            raise OperationError(503, "ML_SERVICE_UNAVAILABLE", "The inference service is unavailable.") from exc
        except (TimeoutError, URLError, OSError) as exc:
            underlying = getattr(exc, "reason", exc)
            if isinstance(underlying, (TimeoutError, timeout)):
                raise OperationError(504, "ML_SERVICE_TIMEOUT", "The inference service timed out.") from exc
            raise OperationError(503, "ML_SERVICE_UNAVAILABLE", "The inference service is unavailable.") from exc
        except (ValueError, TypeError) as exc:
            raise OperationError(502, "MODEL_OUTPUT_INVALID", "The worker returned an invalid response.") from exc

    def health(self):
        return self.call("/health/ready")

    def inventory(self):
        return self.call("/models")["items"]

    def available_models(self):
        try:
            return tuple(ACTIVE.validate_python(self.call("/models/active")["items"]))
        except (KeyError, TypeError, ValidationError) as exc:
            raise OperationError(502, "MODEL_OUTPUT_INVALID", "The worker returned an invalid model list.") from exc

    def registered_model(self, model_id: UUID):
        model = next((entry for entry in self.available_models() if entry.id == model_id), None)
        if model is None:
            raise ModelUnavailable
        return model

    def is_ready(self, model_id: UUID):
        return any(entry.id == model_id for entry in self.available_models())

    def predict_batch(self, model_id, features, flow_ids=None):
        ids = flow_ids if flow_ids is not None else [uuid4() for _ in features]
        result = self.call("/predict/batch", {
            "model_id": str(model_id), "flows": [{"flow_id": str(key), "features": row.model_dump(mode="json")}
                                               for key, row in zip(ids, features, strict=True)],
        })
        try:
            values = PREDICTIONS.validate_python(result["items"])
            if [entry.flow_id for entry in values] != ids:
                raise ValueError("mismatched flow order")
            return values
        except (ValueError, KeyError, TypeError) as exc:
            raise OperationError(502, "MODEL_OUTPUT_INVALID", "The worker returned invalid predictions.") from exc

    def predict_binary(self, model_id, features):
        result, = self.predict_batch(model_id, [features])
        if not isinstance(result, BinaryPrediction):
            raise OperationError(422, "MODEL_TASK_MISMATCH", "The selected model is not binary.")
        return result

    def predict_multiclass(self, model_id, features):
        result, = self.predict_batch(model_id, [features])
        if not isinstance(result, MulticlassPrediction):
            raise OperationError(422, "MODEL_TASK_MISMATCH", "The selected model is not multiclass.")
        return result

    def explain(self, model_id, prediction_id, features, flow_id=None):
        result = self.call("/explain", {"model_id": str(model_id), "prediction_id": str(prediction_id),
                                      "flow": {"flow_id": str(flow_id or prediction_id),
                                               "features": features.model_dump(mode="json")}})
        try:
            explanation = ExplanationResult.model_validate(result)
            if (explanation.base_value is None or explanation.output_value is None or explanation.output_space is None
                    or explanation.additivity_error is None or explanation.additivity_error < 0 or not explanation.attributions
                    or abs(explanation.base_value + sum(item.contribution for item in explanation.attributions)
                           - explanation.output_value) > 1e-6 + 1e-5 * abs(explanation.output_value)):
                raise ValueError("additivity mismatch")
            return explanation
        except ValueError as exc:
            raise OperationError(502, "EXPLANATION_NOT_ADDITIVE", "The worker returned invalid attributions.") from exc
