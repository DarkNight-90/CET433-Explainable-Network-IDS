"""Private HTTP worker. Its process never fits estimators or reads datasets."""

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
import logging
import os
from pathlib import Path
from time import monotonic
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from .activation import load
from .contracts import Batch, Explain, MAX_EXPLAIN, Predict
from .engine import ActiveModel, InferenceError, global_importance
from .registry import catalog, runtime_verified

LOG = logging.getLogger("cet433.ml")


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid")
    port: int = Field(default=8001, ge=1024, le=65535)
    artifact_root: Path = Path("/trusted")
    active_id: UUID | None = None
    native_manifest_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    research_bundle_sha256: str | None = Field(default=None, pattern=r"^[0-9a-f]{64}$")
    request_bytes: int = Field(default=262144, ge=2048, le=1048576)
    timeout_sec: int = Field(default=10, ge=1, le=30)

    @classmethod
    def environment(cls):
        fields = {key: os.environ[f"CET433_ML_{key.upper()}"] for key in cls.model_fields
                  if f"CET433_ML_{key.upper()}" in os.environ}
        return cls.model_validate(fields)


class Worker:
    def __init__(self, settings: Settings, active: ActiveModel | None = None):
        self.settings = settings
        self.entries = catalog()
        self.qualified = runtime_verified()
        self.active = active
        self.research_models = {}
        if settings.research_bundle_sha256 and self.qualified and active is None:
            from .native import load_research_bundle
            try:
                models = load_research_bundle(settings.artifact_root, settings.research_bundle_sha256)
            except Exception as exc:
                LOG.warning(json.dumps({"event": "research_bundle_rejected", "reason": type(exc).__name__}))
            else:
                for model, entry in models:
                    self.research_models[model.registration.id] = model
                    self.entries.append(entry)
        elif settings.active_id is not None and active is None:
            row = next((entry for entry in self.entries if entry["model"]["id"] == str(settings.active_id)), None)
            if settings.native_manifest_sha256 and self.qualified:
                from .native import load_native
                try:
                    self.active, entry = load_native(settings.artifact_root, settings.native_manifest_sha256, settings.active_id)
                except Exception as exc:
                    LOG.warning(json.dumps({"event": "native_activation_rejected", "reason": type(exc).__name__}))
                else:
                    self.entries.append(entry)
            elif row and self.qualified:
                try:
                    self.active = load(settings.artifact_root, row)
                except Exception as exc:
                    LOG.warning(json.dumps({"event": "activation_rejected", "reason": type(exc).__name__}))
                else:
                    row.update(custody="producer_confirmed_and_replayed", artifact_verified=True, available=True)
            else:
                LOG.warning(json.dumps({"event": "activation_rejected", "reason": "unknown_model_or_runtime"}))

    def dispatch(self, method, path, body):
        if method == "GET" and path == "/health/live":
            return {"status": "live"}
        if method == "GET" and path == "/health/ready":
            if not self.qualified:
                raise InferenceError(503, "RUNTIME_NOT_QUALIFIED", "The scientific runtime is unavailable.")
            return {"status": "ready", "models_available": len(self.research_models) + int(self.active is not None)}
        if method == "GET" and path == "/models":
            return {"items": self.entries}
        if method == "GET" and path == "/models/active":
            available = list(self.research_models.values()) + ([self.active] if self.active else [])
            return {"items": [model.registration.model_dump(mode="json") for model in available]}
        schemas = {"/predict": Predict, "/predict/batch": Batch, "/explain": Explain, "/explain/global": Batch}
        if method != "POST" or path not in schemas:
            raise InferenceError(404, "NOT_FOUND", "Endpoint not found.")
        payload = schemas[path].model_validate_json(body)
        model = self.research_models.get(payload.model_id)
        if model is None and self.active and payload.model_id == self.active.registration.id:
            model = self.active
        if not self.qualified or model is None:
            raise InferenceError(503, "MODEL_UNAVAILABLE", "The requested inference model is unavailable.")
        if path == "/explain":
            result, = model.explain([payload.flow], [payload.prediction_id])
            return result.model_dump(mode="json")
        if path == "/explain/global":
            if len(payload.flows) > MAX_EXPLAIN:
                raise InferenceError(422, "EXPLANATION_LIMIT", "The explanation cohort exceeds 32 flows.")
            explanations = model.explain(payload.flows, [row.flow_id for row in payload.flows])
            return {"sample_count": len(explanations), "output_space": explanations[0].output_space,
                    "target_class": explanations[0].target_class, "items": global_importance(explanations)}
        rows = [payload.flow] if path == "/predict" else payload.flows
        values = [result.model_dump(mode="json") for result in model.predict(rows)]
        return values[0] if path == "/predict" else {"items": values}


def http_server(settings: Settings, worker: Worker, host: str = "0.0.0.0") -> HTTPServer:
    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(settings.timeout_sec)
            super().setup()

        def log_message(self, format, *args):
            pass

        def handle_api(self):
            start = monotonic()
            status = 200
            try:
                rid = str(UUID(self.headers.get("X-Request-ID", "")))
            except ValueError:
                rid = str(uuid4())
            path = self.path.partition("?")[0]
            try:
                body = b""
                if self.command == "POST":
                    length = self.headers.get_all("Content-Length", [])
                    if (len(length) != 1 or len(length[0]) > 10 or not length[0].isascii()
                            or not length[0].isdecimal() or self.headers.get("Transfer-Encoding")):
                        raise InferenceError(400, "INVALID_REQUEST", "A single bounded Content-Length is required.")
                    count = int(length[0])
                    if count > settings.request_bytes:
                        raise InferenceError(413, "REQUEST_TOO_LARGE", "Body exceeds the inference limit.")
                    if self.headers.get_content_type() != "application/json":
                        raise InferenceError(415, "INVALID_REQUEST", "JSON is required.")
                    body = self.rfile.read(count)
                payload = worker.dispatch(self.command, path, body)
                data = json.dumps(payload, allow_nan=False).encode()
            except (ValidationError, TimeoutError):
                status, code, message = 422, "VALIDATION_ERROR", "Invalid inference input."
            except InferenceError as exc:
                status, code, message = exc.status, exc.code, exc.message
            except Exception as exc:
                LOG.error(json.dumps({"event": "worker_error", "error_type": type(exc).__name__, "request_id": rid}))
                status, code, message = 500, "INFERENCE_ERROR", "Inference could not be completed."
            if status != 200:
                data = json.dumps({"error": {"code": code, "message": message, "request_id": rid}}).encode()
            try:
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.send_header("X-Request-ID", rid)
                self.end_headers()
                self.wfile.write(data)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                pass
            LOG.info(json.dumps({"event": "inference_http", "method": self.command, "status": status,
                                 "request_id": rid, "duration_ms": round((monotonic() - start) * 1000, 3)}))

        do_GET = do_POST = handle_api

    return HTTPServer((host, settings.port), Handler)


def main():
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    settings = Settings.environment()
    worker = Worker(settings)
    with http_server(settings, worker) as server:
        server.serve_forever()
