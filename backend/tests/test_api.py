import json
from pathlib import Path
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from cet433_api.config import Settings
from cet433_api.features import FEATURE_COLUMNS, UNSWFeatures
from cet433_api.main import create_app
from cet433_api.services import DatabaseUnavailable


def payload(task="binary"):
    return {"task": task, "features": dict.fromkeys(FEATURE_COLUMNS, None) | {"proto": "tcp", "spkts": 2}}


def assert_error(response, status, code):
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == code
    assert UUID(error["request_id"]) == UUID(response.headers["x-request-id"])
    return error


@pytest.mark.parametrize("overrides", [
    {"db_name": "cet433"}, {"db_user": "bad user"}, {"db_port": 0},
    {"db_password": "short"}, {"db_password": "REPLACE_WITH_UNIQUE_DB_PASSWORD"},
    {"environment": "deployment", "db_name": "cet433", "db_sslmode": "disable"},
    {"cors_origins": ["*"]}, {"cors_origins": ["https://allowed.test/path"]},
    {"cors_origins": ["https://name@allowed.test"]}, {"cors_origins": ["http://localhost:99999"]},
])
def test_configuration_validation(app_settings, overrides):
    with pytest.raises(ValidationError):
        Settings(**(app_settings.model_dump() | overrides))


def test_startup_liveness_documentation_and_protected_paths(app_settings):
    with TestClient(create_app(app_settings)) as client:
        response = client.get("/api/v1/health/live")
        assert response.json() == {"status": "live"}
        assert response.status_code == 200
        assert client.get("/api/v1/docs").status_code == 200
        assert "/api/v1/health/live" in client.get("/api/v1/openapi.json").json()["paths"]
        for path in ("network-flows", "ingestion-batches", "alerts", "investigations", "reports", "audit-logs"):
            assert_error(client.get(f"/api/v1/{path}"), 404, "NOT_FOUND")
        assert_error(client.post("/api/v1/health/live"), 405, "METHOD_NOT_ALLOWED")


def test_docs_can_be_disabled(app_settings):
    settings = Settings(**(app_settings.model_dump() | {"docs_enabled": False}))
    with TestClient(create_app(settings)) as client:
        assert_error(client.get("/api/v1/openapi.json"), 404, "NOT_FOUND")
        assert_error(client.get("/api/v1/docs"), 404, "NOT_FOUND")


def test_readiness_uses_migrated_db_with_runtime_role(runtime_settings):
    with TestClient(create_app(runtime_settings)) as client:
        assert client.get("/api/v1/health/ready").json() == {"status": "ready"}


def test_readiness_failure_keeps_liveness(app_settings, monkeypatch):
    app = create_app(app_settings)

    def fail():
        raise DatabaseUnavailable

    with TestClient(app) as client:
        monkeypatch.setattr(app.state.readiness, "check", fail)
        assert_error(client.get("/api/v1/health/ready"), 503, "DATABASE_NOT_READY")
        assert client.get("/api/v1/health/live").status_code == 200


def test_expected_feature_order_and_types():
    expected = json.loads(Path(__file__).with_name("unsw_feature_contract.json").read_text())
    assert tuple(expected) == FEATURE_COLUMNS
    sample = UNSWFeatures.model_validate(payload()["features"])
    assert tuple(sample.model_dump()) == tuple(expected)
    assert sample.ordered_values()[expected.index("spkts")] == 2
    assert {"id", "label", "attack_cat"}.isdisjoint(FEATURE_COLUMNS)


@pytest.mark.parametrize("change", [
    {"label": 1}, {"attack_cat": "Generic"}, {"id": 47}, {"spkts": True}, {"spkts": "5"},
    {"spkts": 2**64}, {"proto": "   "}, {"proto": "x" * 33}, {"dur": "1.5"},
])
def test_invalid_feature_inputs_are_redacted(app_settings, change):
    valid = payload()
    valid["features"].update(change)
    with TestClient(create_app(app_settings)) as client:
        error = assert_error(client.post(f"/api/v1/models/{uuid4()}/predict", json=valid), 422, "VALIDATION_ERROR")
        assert set(error) == {"code", "message", "request_id"}


def test_non_finite_and_missing_features(app_settings):
    with TestClient(create_app(app_settings)) as client:
        data = payload()
        data["features"]["dur"] = float("inf")
        assert_error(client.post(f"/api/v1/models/{uuid4()}/predict", content=json.dumps(data),
                                 headers={"Content-Type": "application/json"}), 422, "VALIDATION_ERROR")
        data = payload()
        del data["features"]["dur"]
        assert_error(client.post(f"/api/v1/models/{uuid4()}/predict", json=data), 422, "VALIDATION_ERROR")


def test_model_unavailable_for_every_inference_route(app_settings):
    root = f"/api/v1/models/{uuid4()}"
    with TestClient(create_app(app_settings)) as client:
        for suffix in ("", "/readiness", f"/predictions/{uuid4()}/explanation"):
            assert_error(client.get(root + suffix), 503, "MODEL_UNAVAILABLE")
        for task in ("binary", "multiclass"):
            assert_error(client.post(root + "/predict", json=payload(task)), 503, "MODEL_UNAVAILABLE")


def test_request_size_limits_for_declared_and_streamed_bodies(app_settings):
    path = f"/api/v1/models/{uuid4()}/predict"
    with TestClient(create_app(app_settings)) as client:
        assert_error(client.post(path, content=b"x" * 4097), 413, "REQUEST_TOO_LARGE")
        streamed = (chunk for chunk in [b"x" * 2048, b"x" * 2048, b"x"])
        assert_error(client.post(path, content=streamed), 413, "REQUEST_TOO_LARGE")


def test_cors_allowlist_and_correlation(app_settings, capsys):
    with TestClient(create_app(app_settings)) as client:
        rid = str(uuid4())
        response = client.get("/api/v1/health/live", headers={"X-Request-ID": rid, "Origin": "http://localhost:5173"})
        assert response.headers["x-request-id"] == rid
        assert response.headers["access-control-allow-origin"] == "http://localhost:5173"
        assert "X-Request-ID" in response.headers["access-control-expose-headers"]
        response = client.get("/api/v1/health/live", headers={"X-Request-ID": "invalid", "Origin": "https://denied.test"})
        assert str(UUID(response.headers["x-request-id"])) != "invalid"
        assert "access-control-allow-origin" not in response.headers
        path = "/api/v1/health/live"
        response = client.options(path, headers={"Origin": "http://localhost:5173", "Access-Control-Request-Method": "GET"})
        assert response.status_code == 200 and UUID(response.headers["x-request-id"])
        response = client.options(path, headers={"Origin": "https://denied.test", "Access-Control-Request-Method": "GET"})
        assert_error(response, 400, "CORS_DENIED")
    events = [json.loads(line) for line in capsys.readouterr().err.splitlines()]
    assert any(event["event"] == "request_completed" and event["request_id"] == rid and event["status"] == 200
               for event in events)


def test_unhandled_errors_hide_exception_details(app_settings, monkeypatch):
    app = create_app(app_settings)

    def fail():
        raise RuntimeError("test-only sensitive value")

    with TestClient(app, raise_server_exceptions=False) as client:
        monkeypatch.setattr(app.state.readiness, "check", fail)
        response = client.get("/api/v1/health/ready")
        assert_error(response, 500, "INTERNAL_ERROR")
        assert "test-only sensitive value" not in response.text
