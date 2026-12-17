"""Transactional local SOC records and database summaries."""

from hashlib import sha256
import json
from uuid import UUID

from fastapi.encoders import jsonable_encoder
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from .demo_errors import OperationError
from .features import FEATURE_COLUMNS
from .models import (
    Alert, AuditLog, IngestionBatch, Investigation, InvestigationNote, NetworkFlow, Prediction, Report,
)

ALERT_TRANSITIONS = {"new": {"acknowledged"}, "acknowledged": {"under_investigation"},
                     "under_investigation": {"reviewed"}, "reviewed": {"under_investigation"}}
CASE_TRANSITIONS = {"open": {"in_progress"}, "in_progress": {"closed"}, "closed": {"in_progress"}}


def item(session, model, key, *, lock=False):
    query = select(model).where(model.id == key)
    obj = session.scalar(query.with_for_update() if lock else query)
    if obj is None:
        raise OperationError(404, "NOT_FOUND", "The requested record was not found.")
    return obj


def page(session, query, model, limit, offset, render):
    count = session.scalar(select(func.count()).select_from(query.order_by(None).subquery()))
    entries = session.scalars(query.order_by(model.created_at.desc(), model.id.desc()).limit(limit).offset(offset))
    return {"items": [render(entry) for entry in entries], "total": count, "limit": limit, "offset": offset}


def fields(row, *names):
    return {name: getattr(row, name) for name in ("id", "created_at", *names)}


def batch_view(row):
    return fields(row, "dataset_key", "source_name", "source_kind", "source_sha256", "row_count", "feature_schema", "status")


def flow_summary(row):
    return fields(row, "batch_id", "row_number", "source_row_id", "proto", "service", "state", "dur",
                  "spkts", "dpkts", "ground_truth_label", "ground_truth_family")


def flow_detail(row):
    return flow_summary(row) | {"features": {name: getattr(row, name) for name in FEATURE_COLUMNS},
                                "feature_order": FEATURE_COLUMNS}


def alert_view(row):
    return fields(row, "title", "severity", "status", "prediction_id", "context") | {
        "flow_id": row.synthetic_flow_id if row.prediction_id is None else row.prediction.flow_id,
        "origin": "synthetic_demo" if row.prediction_id is None else "model_prediction",
        "investigation_id": row.investigation.id if row.investigation else None,
    }


def case_view(row, detail=False):
    view = fields(row, "alert_id", "status", "findings") | {"title": row.alert.title}
    if detail:
        view.update(alert=alert_view(row.alert), notes=[fields(note, "body") for note in sorted(
            row.notes, key=lambda note: (note.created_at, note.id)
        )])
    return view


def log(session: Session, request_id: UUID, action: str, resource_type: str, resource_id: UUID, **details) -> None:
    session.add(AuditLog(request_id=request_id, action=action, resource_type=resource_type, resource_id=resource_id,
                         outcome="success", details={"operator": "local demo operator", **details}))


def transition(row, target, allowed):
    if target is None or target == row.status:
        return
    if target not in allowed[row.status]:
        raise OperationError(409, "INVALID_TRANSITION", "The requested status change is not allowed.")
    row.status = target


def create_report(session: Session, investigation_id: UUID, request_id: UUID) -> Report:
    case = item(session, Investigation, investigation_id, lock=True)
    snapshot = jsonable_encoder({"provenance": "Local SOC investigation snapshot", "investigation": case_view(case, True)})
    digest = sha256(json.dumps(snapshot, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    old = session.scalar(select(Report).where(Report.investigation_id == case.id, Report.content_sha256 == digest))
    if old:
        return old
    report = Report(investigation_id=case.id, kind="technical", artifact_reference="database:investigation-snapshot",
                    content_sha256=digest, content=snapshot)
    session.add(report)
    session.flush()
    log(session, request_id, "report.created", "report", report.id)
    return report


def report_view(row):
    return fields(row, "investigation_id", "evaluation_run_id", "kind", "content_sha256")


def grouped(session, entity, column, condition=None):
    statement = select(column, func.count()).select_from(entity).group_by(column).order_by(column)
    if condition is not None:
        statement = statement.where(condition)
    return dict(session.execute(statement).all())


def count(session, entity, condition=None):
    query = select(func.count()).select_from(entity)
    return session.scalar(query if condition is None else query.where(condition))


def seed_scenarios(session: Session, request_id: UUID):
    session.execute(text("SELECT pg_advisory_xact_lock(4330407)"))
    key = "cet433-synthetic-soc-v1"
    previous = session.scalar(select(IngestionBatch).where(IngestionBatch.dataset_key == key,
                                                           IngestionBatch.source_kind == "synthetic"))
    if previous:
        return batch_view(previous)
    scenarios = [
        ("Unusual outbound transfer", "high", "tcp", "http", 12.8, 18200,
         "Scripted outbound volume. Compare with scheduled backup activity."),
        ("Unexpected service mix", "medium", "udp", "dns", 3.1, 940,
         "Scripted DNS activity. Check the expected service profile."),
        ("Short inbound session", "low", "tcp", "-", .7, 180,
         "Scripted short session for a routine analyst review."),
    ]
    digest = sha256(json.dumps(scenarios, separators=(",", ":")).encode()).hexdigest()
    batch = IngestionBatch(dataset_key=key, source_name="Built-in synthetic scenarios v1", source_kind="synthetic",
                           source_sha256=digest, status="complete", row_count=len(scenarios))
    session.add(batch)
    for index, (title, severity, proto, service, duration, sent, context) in enumerate(scenarios, 1):
        flow = NetworkFlow(batch=batch, row_number=index, proto=proto, service=service, dur=duration,
                           sbytes=sent, state="FIN", spkts=index * 2, dpkts=index)
        session.add(Alert(synthetic_flow=flow, scenario_key=f"{key}:{index}", title=title,
                          severity=severity, context=context))
    session.flush()
    log(session, request_id, "demo.scenarios_loaded", "batch", batch.id)
    return batch_view(batch)
