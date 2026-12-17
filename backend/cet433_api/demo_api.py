"""Same-origin operational API for the explicit local single-operator mode."""

from collections.abc import Generator
import csv
import io
from typing import Annotated, Literal
from urllib.parse import urlsplit
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request, Response

from pydantic import BaseModel, ConfigDict, Field, StringConstraints
from sqlalchemy import Integer, String, cast, func, or_, select
from sqlalchemy.orm import Session, joinedload, selectinload
from starlette.concurrency import run_in_threadpool

from . import demo_store as store
from .demo_errors import OperationError
from .features import FEATURE_COLUMNS
from .ingestion import parse_csv, persist_import, validate_upload
from .models import (
    Alert, AuditLog, EvaluationRun, Explanation, IngestionBatch, Investigation, InvestigationNote, NetworkFlow, Prediction, Report,
)

from .services import DatabaseUnavailable, prediction_view
from .remote_ml import RemoteProvider

Severity = Literal["low", "medium", "high", "critical"]
AlertStatus = Literal["new", "acknowledged", "under_investigation", "reviewed"]
CaseStatus = Literal["open", "in_progress", "closed"]
Limit = Annotated[int, Query(ge=1, le=100)]
Offset = Annotated[int, Query(ge=0, le=1_000_000)]
Search = Annotated[str | None, Query(max_length=120)]


def local_gate(request: Request):
    settings = request.app.state.settings
    allowed = {"127.0.0.1", "localhost", "[::1]"}
    if settings.environment == "test":
        allowed.add("testserver")
    try:
        hostname = urlsplit("//" + request.headers["host"]).hostname
    except (KeyError, ValueError):
        hostname = None
    if settings.app_mode != "local_demo" or hostname not in (allowed | {"::1"}):
        raise OperationError(404, "NOT_FOUND", "The requested endpoint is unavailable.")
    if request.method not in {"GET", "HEAD"}:
        origin = request.headers.get("origin")
        if (origin is not None and origin != "http://" + request.headers["host"]
                or request.headers.get("sec-fetch-site") == "cross-site"):
            raise OperationError(403, "ORIGIN_DENIED", "Use the same-origin local dashboard.")


router = APIRouter(prefix="/api/v1", dependencies=[Depends(local_gate)])


def transaction(request: Request) -> Generator[Session, None, None]:
    with request.app.state.database.transaction() as session:
        yield session


DB = Annotated[Session, Depends(transaction, scope="function")]


def correlation(request):
    return UUID(request.state.request_id)


class Payload(BaseModel):
    model_config = ConfigDict(extra="forbid")


class AlertPatch(Payload):
    severity: Severity | None = None
    status: AlertStatus | None = None


class CaseCreate(Payload):
    alert_id: UUID


class CasePatch(Payload):
    status: CaseStatus | None = None
    findings: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)] | None = None


class NoteCreate(Payload):
    body: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


class ReportCreate(Payload):
    investigation_id: UUID


class BatchInference(Payload):
    flow_ids: Annotated[list[UUID], Field(min_length=1, max_length=100)]


@router.post("/flows/import", status_code=201, tags=["flows"])
async def import_flows(
    request: Request,
    filename: Annotated[str, Query(min_length=5, max_length=200)],
    dataset: Annotated[str, Query(pattern=r"^[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}$")],
):
    validate_upload(filename)
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "text/csv":
        raise OperationError(415, "CSV_REQUIRED", "Send the file as text/csv.")
    content = await request.body()

    def persist():
        checksum, rows = parse_csv(filename, content)
        with request.app.state.database.transaction() as session:
            batch = persist_import(session, dataset, filename, checksum, rows)
            store.log(session, correlation(request), "flows.imported", "batch", batch.id, rows=len(rows))
            return store.batch_view(batch)

    return await run_in_threadpool(persist)


def flow_query(search, protocol, batch_id):
    stmt = select(NetworkFlow).join(NetworkFlow.batch).where(IngestionBatch.source_kind != "historical")
    if search:
        stmt = stmt.where(or_(*(column.icontains(search, autoescape=True) for column in (
            NetworkFlow.proto, NetworkFlow.service, NetworkFlow.state, cast(NetworkFlow.ground_truth_family, String),
            IngestionBatch.dataset_key,
        ))))
    if protocol:
        stmt = stmt.where(func.lower(NetworkFlow.proto) == protocol.lower())
    if batch_id:
        stmt = stmt.where(NetworkFlow.batch_id == batch_id)
    return stmt


@router.get("/flows", tags=["flows"])
def flows(session: DB, q: Search = None, protocol: Search = None, batch_id: UUID | None = None,
          limit: Limit = 20, offset: Offset = 0):
    return store.page(session, flow_query(q, protocol, batch_id), NetworkFlow, limit, offset, store.flow_summary)


@router.get("/flows/export", tags=["flows"])
def export_flows(session: DB, q: Search = None, protocol: Search = None, batch_id: UUID | None = None):
    rows = session.scalars(flow_query(q, protocol, batch_id).order_by(NetworkFlow.batch_id, NetworkFlow.row_number).limit(10001)).all()
    if len(rows) > 10000:
        raise OperationError(413, "EXPORT_LIMIT", "Filter the export to at most 10,000 flows.")
    output = io.StringIO(newline="")
    writer = csv.writer(output)
    writer.writerow(["id", *FEATURE_COLUMNS, "attack_cat", "label"])
    for row in rows:
        values = [getattr(row, name) for name in FEATURE_COLUMNS]
        # Escape spreadsheet formula prefixes on text values, including leading whitespace.
        safe = ["'" + value if isinstance(value, str) and value != "-" and value.lstrip().startswith(("=", "+", "-", "@"))
                else value for value in values]
        writer.writerow([row.source_row_id, *safe, row.ground_truth_family, row.ground_truth_label])
    return Response(output.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="network-flows.csv"'})


@router.get("/flows/template", tags=["flows"])
def flow_template():
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=FEATURE_COLUMNS)
    writer.writeheader()
    for proto, service, packets in (("tcp", "http", 3), ("udp", "dns", 2)):
        writer.writerow({"proto": proto, "service": service, "state": "FIN", "spkts": packets, "dur": .6})
    return Response(buffer.getvalue(), media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="cet433-synthetic-example.csv"'})


@router.get("/flows/{flow_id}", tags=["flows"])
def flow(flow_id: UUID, session: DB):
    row = store.item(session, NetworkFlow, flow_id)
    return store.flow_detail(row) | {"predictions": [prediction_view(item) for item in session.scalars(
        select(Prediction).where(Prediction.flow_id == flow_id).order_by(Prediction.created_at.desc()).limit(20)
    )]}


@router.get("/batches", tags=["flows"])
def batches(session: DB, limit: Limit = 20, offset: Offset = 0):
    stmt = select(IngestionBatch).where(IngestionBatch.source_kind != "historical")
    return store.page(session, stmt, IngestionBatch, limit, offset, store.batch_view)


@router.get("/batches/{batch_id}", tags=["flows"])
def batch(batch_id: UUID, session: DB):
    entry = store.item(session, IngestionBatch, batch_id)
    if entry.source_kind == "historical":
        raise OperationError(404, "NOT_FOUND", "The requested batch was not found.")
    return store.batch_view(entry)


@router.post("/demo/seed", tags=["operations"])
def seed(request: Request, session: DB):
    return store.seed_scenarios(session, correlation(request))


@router.get("/alerts", tags=["operations"])
def alerts(session: DB, severity: Severity | None = None, status: AlertStatus | None = None,
           q: Search = None, limit: Limit = 20, offset: Offset = 0):
    stmt = select(Alert).options(joinedload(Alert.prediction), joinedload(Alert.investigation))
    if severity:
        stmt = stmt.where(Alert.severity == severity)
    if status:
        stmt = stmt.where(Alert.status == status)
    if q:
        stmt = stmt.where(Alert.title.icontains(q, autoescape=True))
    return store.page(session, stmt, Alert, limit, offset, store.alert_view)


@router.get("/alerts/{alert_id}", tags=["operations"])
def alert(alert_id: UUID, session: DB):
    return store.alert_view(store.item(session, Alert, alert_id))


@router.patch("/alerts/{alert_id}", tags=["operations"])
def update_alert(alert_id: UUID, payload: AlertPatch, request: Request, session: DB):
    row = store.item(session, Alert, alert_id, lock=True)
    before = (row.status, row.severity)
    store.transition(row, payload.status, store.ALERT_TRANSITIONS)
    if payload.severity:
        row.severity = payload.severity
    if before != (row.status, row.severity):
        store.log(session, correlation(request), "alert.updated", "alert", row.id, status=row.status, severity=row.severity)
    return store.alert_view(row)


@router.get("/investigations", tags=["operations"])
def investigations(session: DB, status: CaseStatus | None = None, limit: Limit = 20, offset: Offset = 0):
    stmt = select(Investigation).options(joinedload(Investigation.alert))
    if status:
        stmt = stmt.where(Investigation.status == status)
    return store.page(session, stmt, Investigation, limit, offset, store.case_view)


@router.post("/investigations", status_code=201, tags=["operations"])
def create_investigation(payload: CaseCreate, request: Request, session: DB):
    alert = store.item(session, Alert, payload.alert_id, lock=True)
    if alert.investigation:
        raise OperationError(409, "CASE_EXISTS", "The alert already has an investigation.")
    row = Investigation(alert=alert)
    session.add(row)
    session.flush()
    store.log(session, correlation(request), "investigation.created", "investigation", row.id)
    return store.case_view(row, True)


@router.get("/investigations/{case_id}", tags=["operations"])
def investigation(case_id: UUID, session: DB):
    return store.case_view(store.item(session, Investigation, case_id), True)


@router.patch("/investigations/{case_id}", tags=["operations"])
def update_case(case_id: UUID, payload: CasePatch, request: Request, session: DB):
    row = store.item(session, Investigation, case_id, lock=True)
    before = (row.status, row.findings)
    store.transition(row, payload.status, store.CASE_TRANSITIONS)
    if "findings" in payload.model_fields_set:
        row.findings = payload.findings
    if before != (row.status, row.findings):
        store.log(session, correlation(request), "investigation.updated", "investigation", row.id, status=row.status)
    return store.case_view(row, True)


@router.post("/investigations/{case_id}/notes", status_code=201, tags=["operations"])
def add_note(case_id: UUID, payload: NoteCreate, request: Request, session: DB):
    case = store.item(session, Investigation, case_id, lock=True)
    if case.status == "closed":
        raise OperationError(409, "CASE_CLOSED", "Reopen the investigation before adding notes.")
    note = InvestigationNote(investigation=case, body=payload.body)
    session.add(note)
    session.flush()
    store.log(session, correlation(request), "investigation.note_added", "investigation", case_id, note_id=str(note.id))
    return store.fields(note, "body")


@router.get("/reports", tags=["reports"])
def reports(session: DB, case_id: UUID | None = None, limit: Limit = 20, offset: Offset = 0):
    query = select(Report).where(Report.investigation_id.is_not(None))
    if case_id:
        query = query.where(Report.investigation_id == case_id)
    return store.page(session, query, Report, limit, offset, store.report_view)


@router.post("/reports", status_code=201, tags=["reports"])
def report(payload: ReportCreate, request: Request, session: DB):
    return store.report_view(store.create_report(session, payload.investigation_id, correlation(request)))


@router.get("/reports/{report_id}/export", tags=["reports"])
def export_report(report_id: UUID, session: DB):
    import json
    row = store.item(session, Report, report_id)
    if row.content is None:
        raise OperationError(404, "NOT_FOUND", "No operational report snapshot is stored.")
    return Response(json.dumps(row.content, sort_keys=True, separators=(",", ":")), media_type="application/json",
                    headers={"Content-Disposition": f'attachment; filename="investigation-{row.id}.json"',
                             "X-Content-SHA256": row.content_sha256})


@router.get("/dashboard/summary", tags=["dashboard"])
def summary(session: DB, request: Request):
    attacks = Prediction.predicted_class != "Normal"
    binary = Prediction.task == "binary"
    bucket = NetworkFlow.ground_truth_label * 2 + cast(attacks, Integer)
    grouped = dict(session.execute(select(
        bucket, func.count(),
    ).join(Prediction, Prediction.flow_id == NetworkFlow.id).where(
        binary, NetworkFlow.ground_truth_label.is_not(None),
    ).group_by(bucket)).all())
    tn, fp, fn, tp = (grouped.get(index, 0) for index in range(4))
    return {
        "attack_predictions": store.count(session, Prediction, attacks),
        "normal_predictions": store.count(session, Prediction, ~attacks),
        "labeled_decisions": {key: grouped.get(index, 0) for index, key in enumerate(("tn", "fp", "fn", "tp"))},
        "labeled_rates": {"precision": tp / (tp + fp) if tp + fp else None,
                          "recall": tp / (tp + fn) if tp + fn else None,
                          "fpr": fp / (fp + tn) if fp + tn else None},
        "imported_flows": session.scalar(select(func.count()).select_from(NetworkFlow).join(NetworkFlow.batch)
                                        .where(IngestionBatch.source_kind == "import")),
        "imported_batches": store.count(session, IngestionBatch, IngestionBatch.source_kind == "import"),
        "synthetic_flows": session.scalar(select(func.count()).select_from(NetworkFlow).join(NetworkFlow.batch)
                                         .where(IngestionBatch.source_kind == "synthetic")),
        "predictions": store.count(session, Prediction), "available_models": len(available_models(request)),
        "alerts": store.count(session, Alert), "investigations": store.count(session, Investigation),
        "case_status": store.grouped(session, Investigation, Investigation.status),
    }


@router.get("/dashboard/traffic", tags=["dashboard"])
def traffic(session: DB):
    day = func.date_trunc("day", IngestionBatch.created_at).label("day")
    query = (select(day, IngestionBatch.source_kind, func.count(NetworkFlow.id).label("flows"))
             .join(NetworkFlow, NetworkFlow.batch_id == IngestionBatch.id)
             .where(IngestionBatch.source_kind != "historical")
             .group_by(day, IngestionBatch.source_kind).order_by(day.desc()).limit(60))
    return [dict(row) for row in session.execute(query).mappings()]


@router.get("/dashboard/alerts", tags=["dashboard"])
def alert_stats(session: DB):
    synthetic = Alert.prediction_id.is_(None)
    return {"by_severity": store.grouped(session, Alert, Alert.severity), "by_status": store.grouped(session, Alert, Alert.status),
            "synthetic": store.count(session, Alert, synthetic), "model_generated": store.count(session, Alert, ~synthetic)}


@router.get("/dashboard/activity", tags=["dashboard"])
def activity(session: DB, limit: Limit = 20, offset: Offset = 0):
    return store.page(session, select(AuditLog), AuditLog, limit, offset,
                      lambda row: store.fields(row, "action", "resource_type", "resource_id", "outcome", "details"))


@router.get("/dashboard/system", tags=["dashboard"])
def system(request: Request):
    try:
        request.app.state.readiness.check()
        database = "ready"
    except DatabaseUnavailable:
        database = "unavailable"
    available = available_models(request)
    ml_service = "unconfigured"
    if isinstance(request.app.state.provider, RemoteProvider):
        try:
            request.app.state.provider.health()
            ml_service = "ready"
        except OperationError:
            ml_service = "unavailable"
    return {"ml_service": ml_service, "backend": "live", "database": database, "model": "ready" if available else "unavailable",
            "available_models": len(available), "mode": "local_demo"}


@router.get("/research/evaluations", tags=["research"])
def research(session: DB):
    query = (select(EvaluationRun).where(EvaluationRun.provenance["source"].astext == "historical_manifest")
             .options(joinedload(EvaluationRun.model), selectinload(EvaluationRun.metrics)).order_by(EvaluationRun.run_key))
    return [{
        "id": row.run_key, "model": row.model.name, "metrics": {metric.name: metric.value for metric in row.metrics},
        **row.provenance,
    } for row in session.scalars(query)]


@router.post("/models/{model_id}/predict-batch", tags=["models"])
def batch_inference(model_id: UUID, payload: BatchInference, request: Request):
    return request.app.state.inference.predict_batch(model_id, payload.flow_ids, request.app.state.database,
                                                     correlation(request))


@router.post("/models/{model_id}/predictions/{prediction_id}/explanation", tags=["models"])
def persist_explanation(model_id: UUID, prediction_id: UUID, request: Request):
    return request.app.state.inference.explain_prediction(model_id, prediction_id, request.app.state.database)


def available_models(request):
    try:
        return request.app.state.provider.available_models()
    except OperationError:
        return ()


@router.get("/model-inventory", tags=["models"])
def model_inventory(request: Request):
    provider = request.app.state.provider
    if not isinstance(provider, RemoteProvider):
        return {"items": [], "service": "unconfigured"}
    return {"items": provider.inventory(), "service": "ready"}


@router.post("/models/{model_id}/analyze-import/{batch_id}", tags=["models"])
def analyze_import(model_id: UUID, batch_id: UUID, request: Request, session: DB, offset: Offset = 0):
    batch = store.item(session, IngestionBatch, batch_id)
    if batch.source_kind != "import" or batch.status != "complete" or offset >= batch.row_count:
        raise OperationError(422, "INVALID_BATCH", "Choose a completed import and a valid analysis offset.")
    ids = list(session.scalars(select(NetworkFlow.id).where(NetworkFlow.batch_id == batch.id)
                               .order_by(NetworkFlow.row_number).offset(offset).limit(100)))
    data = request.app.state.inference.predict_batch(model_id, ids, request.app.state.database, correlation(request))
    next_offset = offset + len(ids)
    return data | {"total": batch.row_count, "next_offset": next_offset if next_offset < batch.row_count else None}


@router.get("/predictions", tags=["models"])
def predictions(session: DB, limit: Limit = 20, offset: Offset = 0):
    return store.page(session, select(Prediction), Prediction, limit, offset, prediction_view)


@router.get("/predictions/{prediction_id}/explanation-view", tags=["models"])
def explanation_view(prediction_id: UUID, session: DB):
    prediction = store.item(session, Prediction, prediction_id)
    explanation = session.scalar(select(Explanation).where(Explanation.prediction_id == prediction_id)
                                 .order_by(Explanation.created_at.desc(), Explanation.id.desc()).limit(1))
    if explanation is None:
        return {"prediction": prediction_view(prediction), "explanation": None, "global": None}
    detail = store.fields(explanation, "method", "target_class", "background_sha256", "attributions")
    detail["version"] = explanation.explainer_version
    detail.update(explanation.attribution_details)
    space = explanation.attribution_details.get("output_space")
    combined = {}
    cohort = []
    if space:
        cohort = session.scalars(select(Explanation).join(Explanation.prediction).where(
            Prediction.model_version_id == prediction.model_version_id, Prediction.model_sha256 == prediction.model_sha256,
            Explanation.method == explanation.method,
            Explanation.explainer_version == explanation.explainer_version,
            Explanation.target_class == explanation.target_class, Explanation.background_sha256 == explanation.background_sha256,
            Explanation.attribution_details["output_space"].astext == space,
        ).order_by(Explanation.created_at.desc(), Explanation.id.desc()).limit(32)).all()
        for entry in cohort:
            signed = {}
            for value in entry.attributions:
                key = value["original_feature"]
                signed[key] = signed.get(key, 0) + value["contribution"]
            for key, value in signed.items():
                combined[key] = combined.get(key, 0) + abs(value)
    return {"prediction": prediction_view(prediction), "explanation": detail,
            "global": {"sample_count": len(cohort), "items": sorted(
                [{"feature": key, "mean_absolute_contribution": value / len(cohort)} for key, value in combined.items()],
                key=lambda row: (-row["mean_absolute_contribution"], row["feature"]),
            )} if cohort else None}
