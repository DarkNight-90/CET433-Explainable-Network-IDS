from datetime import datetime, timezone
import json
from pathlib import Path
from uuid import uuid4

import pytest
from sqlalchemy import inspect, select, text
from sqlalchemy.exc import IntegrityError, ProgrammingError

from cet433_api.db import SCHEMA_HEAD, Database
from cet433_api.models import (
    Alert, AuditLog, EvaluationRun, Explanation, IngestionBatch, Investigation,
    InvestigationNote, ModelMetric, ModelVersion, NetworkFlow, Prediction, RefreshSession, Report, Role, User,
)

TABLES = {
    "users", "roles", "refresh_sessions", "ingestion_batches", "network_flows", "model_versions", "predictions",
    "explanations", "alerts", "investigations", "investigation_notes", "evaluation_runs", "model_metrics", "reports",
    "audit_logs", "alembic_version",
}


def fixture_batch():
    return IngestionBatch(dataset_key=f"synthetic-{uuid4()}", source_name="fixture.csv", source_sha256="a" * 64)


def flush(session, *rows):
    session.add_all(rows)
    session.flush()


def prediction_context(session, task="binary"):
    batch = fixture_batch()
    flow = NetworkFlow(batch=batch, row_number=1, dur=1.2, proto="tcp")
    model = ModelVersion(name="fixture", version=str(uuid4()), task=task, artifact_sha256="b" * 64,
                         artifact_reference="fixture://model", training_dataset_sha256="c" * 64,
                         training_split_sha256="d" * 64)
    run = EvaluationRun(run_key=str(uuid4()), batch=batch, model=model, split_sha256="e" * 64,
                        code_sha256="f" * 64, environment_sha256="0" * 64)
    flush(session, flow, run)
    return batch, flow, model, run


def new_prediction(batch, flow, model, run, **overrides):
    return Prediction(**({
        "prediction_key": uuid4(), "flow": flow, "batch_id": batch.id, "model": model, "evaluation_run_id": run.id,
        "task": model.task, "model_sha256": model.artifact_sha256,
        "predicted_class": "Attack", "output_score": .8, "decision_threshold": .5,
    } | overrides))


def test_live_schema_revision_connections_and_constraints(database):
    catalog = inspect(database.engine)
    assert set(catalog.get_table_names()) == TABLES
    expected = json.loads(Path(__file__).with_name("unsw_feature_contract.json").read_text())
    columns = catalog.get_columns("network_flows")
    assert [column["name"] for column in columns if column["name"] in expected] == expected
    assert {column["name"] for column in columns} >= {"ground_truth_family", "ground_truth_label"}
    assert next(column for column in columns if column["name"] == "created_at")["type"].timezone
    assert {fk["name"] for fk in catalog.get_foreign_keys("predictions")} == {
        "fk_prediction_flow_context", "fk_prediction_model_context", "fk_prediction_evaluation_context",
    }
    assert {item["name"] for item in catalog.get_unique_constraints("ingestion_batches")} == {"uq_import_source"}
    assert "ix_alert_queue" in {item["name"] for item in catalog.get_indexes("alerts")}
    assert "ck_prediction_task_output" in {item["name"] for item in catalog.get_check_constraints("predictions")}
    with database.transaction() as session:
        assert session.scalar(text("SELECT version_num FROM alembic_version")) == SCHEMA_HEAD
        assert session.scalar(text("SELECT current_setting('TimeZone')")) == "UTC"
        assert session.scalar(text("SELECT current_setting('server_version_num')::int")) >= 170000


def test_runtime_role_can_read_revision_and_operational_tables_but_not_identity_or_ddl(runtime_settings):
    database = Database(runtime_settings)
    try:
        with database.transaction() as session:
            assert session.scalar(text("SELECT version_num FROM alembic_version")) == SCHEMA_HEAD
        with database.transaction() as session:
            session.execute(text("SELECT id FROM network_flows LIMIT 1"))
        for statement in ("SELECT id FROM users", "SELECT id FROM refresh_sessions",
                          "UPDATE predictions SET output_score = output_score WHERE false",
                          "DELETE FROM alembic_version", "CREATE TABLE denied (id integer)"):
            with pytest.raises(ProgrammingError) as raised, database.transaction() as session:
                session.execute(text(statement))
            assert raised.value.orig.sqlstate == "42501"
    finally:
        database.close()


def test_network_and_investigation_relationships(session):
    batch, flow, model, run = prediction_context(session)
    prediction = new_prediction(batch, flow, model, run)
    explanation = Explanation(prediction=prediction, method="fixture", explainer_version="v1",
                              background_sha256="1" * 64, target_class="Attack", attributions=[{"feature": "dur", "value": .2}])
    alert = Alert(prediction=prediction, title="Synthetic alert", severity="medium")
    role = Role(name=f"fixture-{uuid4().hex}")
    analyst = User(email=f"{uuid4().hex}@example.invalid", role=role, password_hash="non-deployable-fixture")
    investigation = Investigation(alert=alert, assigned_to=analyst)
    note = InvestigationNote(investigation=investigation, author=analyst, body="Synthetic note")
    metric = ModelMetric(evaluation=run, name="f1", value=.8)
    report = Report(evaluation=run, created_by=analyst, kind="technical", content_sha256="2" * 64,
                    artifact_reference="fixture://report")
    audit = AuditLog(actor=analyst, action="fixture", outcome="success", request_id=uuid4(), resource_type="alert")
    refresh = RefreshSession(user=analyst, token_digest="3" * 64, expires_at=datetime(2100, 1, 1, tzinfo=timezone.utc))
    flush(session, explanation, note, metric, report, audit, refresh)
    session.expire_all()
    assert batch.flows[0].predictions == [prediction]
    assert prediction.evaluation == run and model.predictions == [prediction]
    assert prediction.explanations == [explanation]
    assert prediction.alert.investigation.notes[0].author == analyst
    assert analyst.refresh_sessions == [refresh]
    assert run.metrics == [metric] and run.reports == [report]
    assert audit.actor.role == role


def test_accepts_multiclass_prediction(session):
    batch, flow, model, run = prediction_context(session, task="multiclass")
    row = new_prediction(batch, flow, model, run, decision_threshold=None, predicted_class="Generic",
                         class_scores={"Normal": .2, "Generic": .8})
    flush(session, row)
    assert row.class_scores["Generic"] == row.output_score


@pytest.mark.parametrize(("changes", "constraint"), [
    ({"model_sha256": "9" * 64}, "fk_prediction_model_context"),
    ({"batch_id": uuid4(), "evaluation_run_id": None}, "fk_prediction_flow_context"),
    ({"decision_threshold": None}, "ck_prediction_task_output"),
    ({"predicted_class": "Normal"}, "ck_prediction_task_output"),
    ({"output_score": 2.0}, "ck_prediction_score"),
])
def test_prediction_context_and_score_enforcement(session, changes, constraint):
    batch, flow, model, run = prediction_context(session)
    with pytest.raises(IntegrityError) as raised, session.begin_nested():
        flush(session, new_prediction(batch, flow, model, run, **changes))
    assert raised.value.orig.diag.constraint_name == constraint


def test_orphans_and_mismatched_evaluation_rejected(session):
    for row in (
        Alert(prediction_id=uuid4(), title="Synthetic", severity="medium"),
        Explanation(prediction_id=uuid4(), method="fixture", explainer_version="v1",
                    background_sha256="a" * 64, target_class="Attack", attributions=[]),
    ):
        with pytest.raises(IntegrityError) as raised, session.begin_nested():
            flush(session, row)
        assert raised.value.orig.sqlstate == "23503"
    batch, flow, model, _ = prediction_context(session)
    _, _, _, other_run = prediction_context(session)
    orphan = Prediction(prediction_key=uuid4(), flow_id=uuid4(), batch_id=batch.id, model_version_id=model.id,
                        task=model.task, model_sha256=model.artifact_sha256, predicted_class="Attack",
                        output_score=.8, decision_threshold=.5)
    with pytest.raises(IntegrityError) as raised, session.begin_nested():
        flush(session, orphan)
    assert raised.value.orig.diag.constraint_name == "fk_prediction_flow_context"
    with pytest.raises(IntegrityError) as raised, session.begin_nested():
        flush(session, new_prediction(batch, flow, model, other_run))
    assert raised.value.orig.diag.constraint_name == "fk_prediction_evaluation_context"


def test_idempotent_imports_and_duplicate_rows(session):
    batch = fixture_batch()
    flush(session, NetworkFlow(batch=batch, row_number=1))
    for obj in (
        IngestionBatch(dataset_key=batch.dataset_key, source_name="copy.csv", source_sha256=batch.source_sha256),
        NetworkFlow(batch_id=batch.id, row_number=1),
    ):
        with pytest.raises(IntegrityError) as raised, session.begin_nested():
            flush(session, obj)
        assert raised.value.orig.sqlstate == "23505"
    flush(session, NetworkFlow(batch=batch, row_number=2))


def test_ground_truth_requires_both_values_and_consistent_family(session):
    batch = fixture_batch()
    flush(session, batch)
    for label, family in ((None, "Generic"), (0, None), (0, "Generic"), (1, "Normal")):
        with pytest.raises(IntegrityError) as raised, session.begin_nested():
            flush(session, NetworkFlow(batch_id=batch.id, row_number=1, ground_truth_label=label, ground_truth_family=family))
        assert raised.value.orig.diag.constraint_name == "ck_flow_ground_truth"


def test_foreign_key_deletion_restrict_and_cascade(session):
    batch = fixture_batch()
    flush(session, NetworkFlow(batch=batch, row_number=1))
    with pytest.raises(IntegrityError) as raised, session.begin_nested():
        session.delete(batch)
        session.flush()
    assert raised.value.orig.sqlstate == "23503"
    user = User(email=f"{uuid4().hex}@example.invalid", role=Role(name=f"fixture-{uuid4().hex}"), password_hash="fixture")
    refresh = RefreshSession(user=user, token_digest="4" * 64, expires_at=datetime(2100, 1, 1, tzinfo=timezone.utc))
    flush(session, refresh)
    refresh_id = refresh.id
    session.delete(user)
    session.flush()
    assert session.scalar(select(RefreshSession.id).where(RefreshSession.id == refresh_id)) is None


def test_explicit_transaction_rollback(database):
    row = fixture_batch()
    key = row.dataset_key
    with pytest.raises(RuntimeError), database.transaction() as session:
        flush(session, row)
        raise RuntimeError("synthetic rollback")
    with database.transaction() as session:
        assert session.scalar(select(IngestionBatch.id).where(IngestionBatch.dataset_key == key)) is None
