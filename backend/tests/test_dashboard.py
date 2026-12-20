import csv
import hashlib
import io
from uuid import uuid4

from fastapi.testclient import TestClient
import pytest
from pydantic import ValidationError

from cet433_api.config import Settings
from cet433_api.features import FEATURE_COLUMNS
from cet433_api.main import create_app
from cet433_api.seed_research import seed


def sample(count=1, updates=None, suffix=("attack_cat", "label")):
    data = io.StringIO()
    writer = csv.DictWriter(data, fieldnames=[*FEATURE_COLUMNS, *suffix])
    writer.writeheader()
    for index in range(count):
        row = dict.fromkeys(FEATURE_COLUMNS, "0") | {
            "proto": "tcp" if index % 2 == 0 else "udp", "service": "-", "state": "FIN", "dur": "",
        }
        row.update({key: {"attack_cat": "Normal", "label": "0"}.get(key, str(index + 1)) for key in suffix})
        writer.writerow(row | (updates or {}))
    return data.getvalue()


@pytest.fixture
def demo(runtime_settings):
    settings = Settings(**(runtime_settings.model_dump() | {"app_mode": "local_demo", "max_body_bytes": 1048576}))
    with TestClient(create_app(settings)) as client:
        yield client


def upload(client, content, dataset=None, filename="synthetic-flows.csv"):
    return client.post("/api/v1/flows/import", params={"filename": filename, "dataset": dataset or str(uuid4())},
                       content=content, headers={"content-type": "text/csv"})


def test_mode_cannot_enable_deployment_or_cross_origin(app_settings, demo):
    with pytest.raises(ValidationError):
        Settings(**(app_settings.model_dump() | {"app_mode": "local_demo", "environment": "deployment", "db_name": "cet433"}))
    denied = demo.post("/api/v1/demo/seed", headers={"Origin": "http://outside.invalid"})
    assert denied.status_code == 403
    assert demo.get("/api/v1/alerts", headers={"Host": "outside.invalid"}).status_code == 404
    assert demo.get("/api/v1/dashboard/system").json()["model"] == "unavailable"


@pytest.mark.parametrize(("content", "file", "code"), [
    ("proto,service\ntcp,http\n", "broken.csv", "INVALID_CSV"),
    (sample(updates={"dur": "Infinity"}), "numbers.csv", "INVALID_CSV"),
    (sample(updates={"dur": "NaN"}), "numbers.csv", "INVALID_CSV"),
    (sample(updates={"spkts": "2.5"}), "numbers.csv", "INVALID_CSV"),
    (sample(updates={"label": "1"}), "labels.csv", "INVALID_CSV"),
    (sample(suffix=("label",)), "labels.csv", "INVALID_CSV"),
    (sample(), "UNSW_NB15_testing-set.csv", "HOLDOUT_PROTECTED"),
])
def test_invalid_csv_rejected(demo, content, file, code):
    result = upload(demo, content, filename=file)
    assert result.status_code == 422
    assert result.json()["error"]["code"] == code


def test_ingestion_filter_pagination_inspection_and_export(demo):
    dataset = "integration-" + uuid4().hex
    raw = sample(15)
    before = demo.get("/api/v1/dashboard/summary").json()
    imported = upload(demo, raw, dataset)
    assert imported.status_code == 201, imported.text
    batch = imported.json()
    assert batch["row_count"] == 15 and batch["source_sha256"] == hashlib.sha256(raw.encode()).hexdigest()
    duplicate = upload(demo, raw, dataset, "renamed.csv")
    assert duplicate.status_code == 409 and duplicate.json()["error"]["code"] == "DUPLICATE_IMPORT"
    base = {"batch_id": batch["id"], "protocol": "tcp", "limit": 3}
    first = demo.get("/api/v1/flows", params=base).json()
    second = demo.get("/api/v1/flows", params=base | {"offset": 3}).json()
    assert first["total"] == second["total"] == 8
    assert {row["id"] for row in first["items"]}.isdisjoint(row["id"] for row in second["items"])
    assert demo.get("/api/v1/flows", params={"q": dataset}).json()["total"] == 15
    flow = demo.get("/api/v1/flows/" + first["items"][0]["id"]).json()
    assert flow["feature_order"] == list(FEATURE_COLUMNS)
    assert flow["features"]["dur"] is None and flow["ground_truth_family"] == "Normal"
    assert "label" not in flow["features"]
    detail = demo.get("/api/v1/batches/" + batch["id"]).json()
    assert detail["dataset_key"] == dataset and detail["row_count"] == 15
    exported = demo.get("/api/v1/flows/export", params={"batch_id": batch["id"]})
    assert exported.status_code == 200
    assert list(csv.reader(io.StringIO(exported.text)))[0] == ["id", *FEATURE_COLUMNS, "attack_cat", "label"]
    after = demo.get("/api/v1/dashboard/summary").json()
    assert after["imported_flows"] - before["imported_flows"] == 15
    assert after["imported_batches"] - before["imported_batches"] == 1
    assert after["predictions"] == before["predictions"] == 0


def test_downloadable_synthetic_template_is_importable(demo):
    response = demo.get("/api/v1/flows/template")
    assert response.status_code == 200
    assert "synthetic" in response.headers["content-disposition"]
    imported = upload(demo, response.text)
    assert imported.status_code == 201 and imported.json()["row_count"] == 2


def test_synthetic_workflow_report_hash_and_model_unavailable(demo):
    seeded = demo.post("/api/v1/demo/seed").json()
    assert demo.post("/api/v1/demo/seed").json()["id"] == seeded["id"]
    listing = demo.get("/api/v1/alerts").json()["items"]
    alert = next(row for row in listing if row["title"] == "Unexpected service mix")
    assert alert["origin"] == "synthetic_demo" and alert["prediction_id"] is None
    uri = "/api/v1/alerts/" + alert["id"]
    if alert["status"] == "new":
        assert demo.patch(uri, json={"status": "reviewed"}).status_code == 409
        assert demo.patch(uri, json={"status": "acknowledged", "severity": "high"}).json()["severity"] == "high"
    elif alert["status"] == "reviewed":
        assert demo.patch(uri, json={"status": "under_investigation"}).status_code == 200
    assert demo.get(uri).status_code == 200
    if alert["investigation_id"]:
        case_id = alert["investigation_id"]
    else:
        case = demo.post("/api/v1/investigations", json={"alert_id": alert["id"]})
        assert case.status_code == 201, case.text
        case_id = case.json()["id"]
    assert demo.post("/api/v1/investigations", json={"alert_id": alert["id"]}).status_code == 409
    case_url = "/api/v1/investigations/" + case_id
    assert demo.patch(case_url, json={"status": "in_progress", "findings": "Fixture review"}).status_code == 200
    marker = "Synthetic note " + str(uuid4())
    note = demo.post(case_url + "/notes", json={"body": marker})
    assert note.status_code == 201, note.text
    assert any(row["body"] == marker for row in demo.get(case_url).json()["notes"])
    created = demo.post("/api/v1/reports", json={"investigation_id": case_id})
    assert created.status_code == 201, created.text
    report = created.json()
    assert demo.post("/api/v1/reports", json={"investigation_id": case_id}).json()["id"] == report["id"]
    exported = demo.get(f"/api/v1/reports/{report['id']}/export")
    assert hashlib.sha256(exported.content).hexdigest() == report["content_sha256"] == exported.headers["x-content-sha256"]
    assert marker in exported.text
    assert demo.patch(case_url, json={"status": "closed"}).status_code == 200
    assert demo.post(case_url + "/notes", json={"body": "Too late"}).status_code == 409
    assert demo.get("/api/v1/dashboard/alerts").json()["model_generated"] == 0
    assert demo.get("/api/v1/dashboard/activity").json()["total"] > 0
    response = demo.post(f"/api/v1/models/{uuid4()}/predict-batch", json={"flow_ids": [alert["flow_id"]]})
    assert response.status_code == 503 and response.json()["error"]["code"] == "MODEL_UNAVAILABLE"


def test_five_historical_results_reconcile_with_recorded_counts(demo, database):
    seed(database)
    rows = demo.get("/api/v1/research/evaluations").json()
    assert len(rows) == 5
    exact_f1 = [.9514106583072109, .9613052819672829, .9614523113680483, .9683792815371762, .9660111883370063]
    for row, expected in zip(rows, exact_f1, strict=True):
        assert row["source"] == "historical_manifest" and row["operating_point"]["status"] == "INFEASIBLE"
        counts = row["matrix"]
        assert sum(counts.values()) == 35068
        derived_f1 = 2 * counts["tp"] / (2 * counts["tp"] + counts["fp"] + counts["fn"])
        assert row["metrics"]["f1"] == pytest.approx(derived_f1)
        assert row["metrics"]["f1"] == pytest.approx(expected)
        assert row["metrics"]["fpr"] == pytest.approx(counts["fp"] / 11200)
    assert demo.get("/api/v1/dashboard/summary").json()["available_models"] == 0


@pytest.mark.parametrize(("task", "is_attack"), [("binary", True), ("binary", False), ("multiclass", True)])
def test_inference_scaffolding_persists_only_test_provider_outputs(session, task, is_attack):
    from contextlib import contextmanager
    from unittest.mock import Mock

    from sqlalchemy import select

    from cet433_api.models import Alert, IngestionBatch, ModelVersion, NetworkFlow, Prediction
    from cet433_api.schemas import Attribution, BinaryPrediction, ExplanationResult, ModelRegistration, MulticlassPrediction
    from cet433_api.services import InferenceService

    name = "test-only-" + uuid4().hex
    model = ModelVersion(name=name, version="fixture", task=task, status="ready", artifact_sha256="a" * 64,
                         artifact_reference="fixture://provider", training_dataset_sha256="b" * 64,
                         training_split_sha256="c" * 64)
    flow = NetworkFlow(batch=IngestionBatch(dataset_key=name, source_name="synthetic.csv", source_sha256="6" * 64),
                       row_number=1, proto="tcp")
    session.add_all([model, flow])
    session.flush()
    registration = ModelRegistration(id=model.id, name=name, version="fixture", task=task, artifact_sha256="a" * 64)
    if task == "binary":
        positive_class = "Attack"
        output = BinaryPrediction(model=registration, predicted_class="Attack" if is_attack else "Normal",
                                  attack_score=.75 if is_attack else .25, decision_threshold=.5)
    else:
        positive_class = "Generic"
        output = MulticlassPrediction(model=registration, predicted_class=positive_class,
                                      class_scores={"Normal": .25, positive_class: .75})
    provider = Mock()
    provider.is_ready.return_value = True
    provider.registered_model.return_value = registration
    provider.predict_batch.return_value = [output]

    @contextmanager
    def transaction():
        with session.begin_nested():
            yield session

    database = Mock(transaction=transaction)
    service = InferenceService(provider)
    result = service.predict_batch(model.id, [flow.id], database, uuid4())
    prediction_id = result["items"][0]["id"]
    record = session.get(Prediction, prediction_id)
    assert record.task == task and record.output_score == (.75 if is_attack else .25)
    alert = session.scalar(select(Alert).where(Alert.prediction_id == prediction_id))
    assert (alert is not None) == is_attack
    if alert:
        assert alert.synthetic_flow_id is None
    provider.explain.return_value = ExplanationResult(
        prediction_id=prediction_id, method="test fixture", version="1",
        background_sha256="d" * 64, target_class=positive_class,
        attributions=[Attribution(feature="proto", contribution=.01)],
    )
    service.explain_prediction(model.id, prediction_id, database)
    saved = service.read_explanation(model.id, prediction_id, database)
    assert saved["target_class"] == positive_class and saved["attributions"][0]["feature"] == "proto"


def test_saved_explanation_view_uses_persisted_explainer_version_and_cohort(session):
    from cet433_api.demo_api import explanation_view
    from cet433_api.models import EvaluationRun, Explanation, IngestionBatch, ModelVersion, NetworkFlow, Prediction

    key = uuid4().hex
    batch = IngestionBatch(dataset_key="explain-view-" + key, source_name="fixture.csv", source_sha256="a" * 64)
    flow = NetworkFlow(batch=batch, row_number=1, proto="tcp")
    model = ModelVersion(name="explain-view-" + key, version="fixture", task="binary", status="ready",
                         artifact_sha256="b" * 64, artifact_reference="fixture://model",
                         training_dataset_sha256="c" * 64, training_split_sha256="d" * 64)
    run = EvaluationRun(run_key=key, batch=batch, model=model, split_sha256="e" * 64,
                        code_sha256="f" * 64, environment_sha256="0" * 64)
    session.add_all([flow, run])
    session.flush()
    prediction = Prediction(prediction_key=uuid4(), flow=flow, batch_id=batch.id, model=model,
                            evaluation_run_id=run.id, task="binary", model_sha256=model.artifact_sha256,
                            predicted_class="Attack", output_score=.8, decision_threshold=.5,
                            inference_details={"service_model_id": str(model.id), "model": model.name,
                                               "version": model.version, "provenance": "test_fixture",
                                               "latency_ms": 1.0, "explanation_available": True})
    explanation = Explanation(
        prediction=prediction, method="Tree SHAP", explainer_version="0.48.0",
        background_sha256="1" * 64, target_class="Attack",
        attributions=[{"feature": "dur", "contribution": .25, "original_feature": "dur"}],
        attribution_details={"output_space": "raw_margin", "base_value": .25, "output_value": .5,
                             "additivity_error": 0.0},
    )
    session.add(explanation)
    session.flush()

    result = explanation_view(prediction.id, session)

    assert result["explanation"]["version"] == "0.48.0"
    assert result["explanation"]["output_space"] == "raw_margin"
    assert result["global"]["sample_count"] == 1
    assert result["global"]["items"][0]["feature"] == "dur"


def test_fixture_prediction_retry_is_idempotent(session):
    from contextlib import contextmanager
    from unittest.mock import Mock
    from sqlalchemy import select
    from cet433_api.models import Alert, IngestionBatch, ModelVersion, NetworkFlow, Prediction
    from cet433_api.schemas import BinaryPrediction, ModelRegistration
    from cet433_api.services import InferenceService

    name = "idempotent-fixture-" + uuid4().hex
    model = ModelVersion(name=name, version="fixture", task="binary", status="ready", artifact_sha256="1" * 64,
                         artifact_reference="fixture://provider", training_dataset_sha256="2" * 64,
                         training_split_sha256="3" * 64)
    flow = NetworkFlow(batch=IngestionBatch(dataset_key=name, source_name="test.csv", source_sha256="4" * 64),
                       row_number=1, proto="tcp")
    session.add_all([model, flow])
    session.flush()
    registered = ModelRegistration(id=uuid4(), name=name, version=model.version, task="binary",
                                   artifact_sha256=model.artifact_sha256, decision_threshold=.7)
    provider = Mock()
    provider.is_ready.return_value = True
    provider.registered_model.return_value = registered
    provider.predict_batch.return_value = [BinaryPrediction(
        model=registered, flow_id=flow.id, predicted_class="Attack", attack_score=.8,
        decision_threshold=.7, provenance="test_fixture", latency_ms=.2, explanation_available=True,
    )]

    @contextmanager
    def transaction():
        with session.begin_nested():
            yield session

    service = InferenceService(provider)
    database = Mock(transaction=transaction)
    first = service.predict_batch(registered.id, [flow.id], database, uuid4())
    retry = service.predict_batch(registered.id, [flow.id], database, uuid4())
    assert first["created"] == retry["reused"] == 1
    assert first["items"] == retry["items"]
    assert provider.predict_batch.call_count == 1
    prediction = session.scalar(select(Prediction).where(Prediction.flow_id == flow.id))
    assert prediction.inference_details["provenance"] == "test_fixture"
    assert session.scalar(select(Alert).where(Alert.prediction_id == prediction.id)).scenario_key is None
