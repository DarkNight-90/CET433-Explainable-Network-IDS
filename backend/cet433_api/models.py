"""Relational storage for the application. Migrations own DDL execution."""

from datetime import datetime
from typing import Any
from uuid import UUID, uuid4

from sqlalchemy import (
    BigInteger, Boolean, CheckConstraint, DateTime, Double, Enum, ForeignKey, ForeignKeyConstraint,
    Index, Integer, String, Text, UniqueConstraint, Uuid, func,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from .db import Base
from .features import ATTACK_FAMILIES, FEATURE_SCHEMA


def status(name: str, *values: str) -> Enum:
    return Enum(*values, name=name, native_enum=False, create_constraint=True, validate_strings=True)


def digest(column: str) -> CheckConstraint:
    return CheckConstraint(f"{column} ~ '^[0-9a-f]{{64}}$'", name=f"ck_{column}_sha256")


class Identity:
    id: Mapped[UUID] = mapped_column(Uuid, primary_key=True, default=uuid4)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), server_default=func.now())


class Role(Identity, Base):
    __tablename__ = "roles"
    name: Mapped[str] = mapped_column(String(40), unique=True)
    description: Mapped[str | None] = mapped_column(Text)
    users: Mapped[list["User"]] = relationship(back_populates="role", passive_deletes="all")


class User(Identity, Base):
    __tablename__ = "users"
    __table_args__ = (CheckConstraint("email = lower(email) AND email = btrim(email)", name="ck_email_normalized"),)
    role_id: Mapped[UUID] = mapped_column(ForeignKey("roles.id", ondelete="RESTRICT"), index=True)
    email: Mapped[str] = mapped_column(String(254), unique=True)
    password_hash: Mapped[str] = mapped_column(Text)
    status: Mapped[str] = mapped_column(status("user_status", "active", "disabled"), server_default="active")
    role: Mapped[Role] = relationship(back_populates="users")
    refresh_sessions: Mapped[list["RefreshSession"]] = relationship(back_populates="user", passive_deletes="all")


class RefreshSession(Identity, Base):
    __tablename__ = "refresh_sessions"
    __table_args__ = (
        digest("token_digest"),
        CheckConstraint("expires_at > created_at", name="ck_refresh_expires"),
        CheckConstraint("revoked_at IS NULL OR revoked_at >= created_at", name="ck_refresh_revoked"),
    )
    user_id: Mapped[UUID] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    token_digest: Mapped[str] = mapped_column(String(64), unique=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    revoked_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True))
    user: Mapped[User] = relationship(back_populates="refresh_sessions")


class IngestionBatch(Identity, Base):
    __tablename__ = "ingestion_batches"
    __table_args__ = (
        digest("source_sha256"),
        CheckConstraint("row_count >= 0", name="ck_ingestion_rows"),
        CheckConstraint(f"feature_schema = '{FEATURE_SCHEMA}'", name="ck_ingestion_schema"),
        UniqueConstraint("dataset_key", "source_sha256", name="uq_import_source"),
    )
    dataset_key: Mapped[str] = mapped_column(String(120))
    source_kind: Mapped[str] = mapped_column(status("ingestion_source_kind", "import", "synthetic", "historical"),
                                             server_default="import")
    source_name: Mapped[str] = mapped_column(String(255))
    source_sha256: Mapped[str] = mapped_column(String(64))
    feature_schema: Mapped[str] = mapped_column(String(32), server_default=FEATURE_SCHEMA)
    status: Mapped[str] = mapped_column(status("ingestion_status", "pending", "complete", "failed"), server_default="pending")
    row_count: Mapped[int] = mapped_column(Integer, server_default="0")
    submitted_by_id: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    submitted_by: Mapped[User | None] = relationship()
    flows: Mapped[list["NetworkFlow"]] = relationship(back_populates="batch", passive_deletes="all")


class NetworkFlow(Identity, Base):
    __tablename__ = "network_flows"
    __table_args__ = (
        UniqueConstraint("batch_id", "row_number", name="uq_batch_row"),
        UniqueConstraint("id", "batch_id", name="uq_flow_batch_identity"),
        CheckConstraint("row_number > 0", name="ck_flow_row_number"),
        CheckConstraint(
            "(ground_truth_label IS NULL AND ground_truth_family IS NULL) OR "
            "(ground_truth_label IS NOT NULL AND ground_truth_family IS NOT NULL AND "
            "((ground_truth_label = 0 AND ground_truth_family = 'Normal') OR "
            "(ground_truth_label = 1 AND ground_truth_family <> 'Normal')))",
            name="ck_flow_ground_truth",
        ),
    )
    batch_id: Mapped[UUID] = mapped_column(ForeignKey("ingestion_batches.id", ondelete="RESTRICT"))
    row_number: Mapped[int] = mapped_column(Integer)
    source_row_id: Mapped[int | None] = mapped_column(BigInteger)
    dur: Mapped[float | None] = mapped_column(Double)
    proto: Mapped[str | None] = mapped_column(String(32))
    service: Mapped[str | None] = mapped_column(String(32))
    state: Mapped[str | None] = mapped_column(String(32))
    spkts: Mapped[int | None] = mapped_column(BigInteger)
    dpkts: Mapped[int | None] = mapped_column(BigInteger)
    sbytes: Mapped[int | None] = mapped_column(BigInteger)
    dbytes: Mapped[int | None] = mapped_column(BigInteger)
    rate: Mapped[float | None] = mapped_column(Double)
    sttl: Mapped[int | None] = mapped_column(BigInteger)
    dttl: Mapped[int | None] = mapped_column(BigInteger)
    sload: Mapped[float | None] = mapped_column(Double)
    dload: Mapped[float | None] = mapped_column(Double)
    sloss: Mapped[int | None] = mapped_column(BigInteger)
    dloss: Mapped[int | None] = mapped_column(BigInteger)
    sinpkt: Mapped[float | None] = mapped_column(Double)
    dinpkt: Mapped[float | None] = mapped_column(Double)
    sjit: Mapped[float | None] = mapped_column(Double)
    djit: Mapped[float | None] = mapped_column(Double)
    swin: Mapped[int | None] = mapped_column(BigInteger)
    stcpb: Mapped[int | None] = mapped_column(BigInteger)
    dtcpb: Mapped[int | None] = mapped_column(BigInteger)
    dwin: Mapped[int | None] = mapped_column(BigInteger)
    tcprtt: Mapped[float | None] = mapped_column(Double)
    synack: Mapped[float | None] = mapped_column(Double)
    ackdat: Mapped[float | None] = mapped_column(Double)
    smean: Mapped[int | None] = mapped_column(BigInteger)
    dmean: Mapped[int | None] = mapped_column(BigInteger)
    trans_depth: Mapped[int | None] = mapped_column(BigInteger)
    response_body_len: Mapped[int | None] = mapped_column(BigInteger)
    ct_srv_src: Mapped[int | None] = mapped_column(BigInteger)
    ct_state_ttl: Mapped[int | None] = mapped_column(BigInteger)
    ct_dst_ltm: Mapped[int | None] = mapped_column(BigInteger)
    ct_src_dport_ltm: Mapped[int | None] = mapped_column(BigInteger)
    ct_dst_sport_ltm: Mapped[int | None] = mapped_column(BigInteger)
    ct_dst_src_ltm: Mapped[int | None] = mapped_column(BigInteger)
    is_ftp_login: Mapped[int | None] = mapped_column(BigInteger)
    ct_ftp_cmd: Mapped[int | None] = mapped_column(BigInteger)
    ct_flw_http_mthd: Mapped[int | None] = mapped_column(BigInteger)
    ct_src_ltm: Mapped[int | None] = mapped_column(BigInteger)
    ct_srv_dst: Mapped[int | None] = mapped_column(BigInteger)
    is_sm_ips_ports: Mapped[int | None] = mapped_column(BigInteger)
    ground_truth_label: Mapped[int | None] = mapped_column(Integer)
    ground_truth_family: Mapped[str | None] = mapped_column(status("flow_attack_family", *ATTACK_FAMILIES))
    batch: Mapped[IngestionBatch] = relationship(back_populates="flows")
    predictions: Mapped[list["Prediction"]] = relationship(
        primaryjoin="NetworkFlow.id == foreign(Prediction.flow_id)", back_populates="flow", passive_deletes="all",
    )


class ModelVersion(Identity, Base):
    __tablename__ = "model_versions"
    __table_args__ = (
        digest("artifact_sha256"), digest("training_dataset_sha256"), digest("training_split_sha256"),
        CheckConstraint(f"feature_schema = '{FEATURE_SCHEMA}'", name="ck_model_schema"),
        UniqueConstraint("name", "version", "task", name="uq_model_version"),
        UniqueConstraint("id", "task", "artifact_sha256", name="uq_model_provenance"),
    )
    name: Mapped[str] = mapped_column(String(120))
    version: Mapped[str] = mapped_column(String(80))
    task: Mapped[str] = mapped_column(status("model_task", "binary", "multiclass"))
    artifact_sha256: Mapped[str] = mapped_column(String(64))
    artifact_reference: Mapped[str] = mapped_column(Text)
    training_dataset_sha256: Mapped[str] = mapped_column(String(64))
    training_split_sha256: Mapped[str] = mapped_column(String(64))
    feature_schema: Mapped[str] = mapped_column(String(32), server_default=FEATURE_SCHEMA)
    status: Mapped[str] = mapped_column(status("model_status", "registered", "ready", "retired"), server_default="registered")
    predictions: Mapped[list["Prediction"]] = relationship(
        primaryjoin="ModelVersion.id == foreign(Prediction.model_version_id)", back_populates="model", passive_deletes="all",
    )


class EvaluationRun(Identity, Base):
    __tablename__ = "evaluation_runs"
    __table_args__ = (
        digest("split_sha256"), digest("code_sha256"), digest("environment_sha256"),
        UniqueConstraint("run_key", name="uq_eval_run_key"),
        UniqueConstraint("id", "batch_id", "model_version_id", name="uq_eval_context"),
    )
    run_key: Mapped[str] = mapped_column(String(120))
    batch_id: Mapped[UUID] = mapped_column(ForeignKey("ingestion_batches.id", ondelete="RESTRICT"), index=True)
    model_version_id: Mapped[UUID] = mapped_column(ForeignKey("model_versions.id", ondelete="RESTRICT"), index=True)
    split_sha256: Mapped[str] = mapped_column(String(64))
    code_sha256: Mapped[str] = mapped_column(String(64))
    environment_sha256: Mapped[str] = mapped_column(String(64))
    provenance: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}")
    status: Mapped[str] = mapped_column(status("evaluation_status", "pending", "running", "complete", "failed"), server_default="pending")
    batch: Mapped[IngestionBatch] = relationship()
    model: Mapped[ModelVersion] = relationship()
    metrics: Mapped[list["ModelMetric"]] = relationship(back_populates="evaluation", passive_deletes="all")
    reports: Mapped[list["Report"]] = relationship(back_populates="evaluation", passive_deletes="all")


class Prediction(Identity, Base):
    __tablename__ = "predictions"
    __table_args__ = (
        ForeignKeyConstraint(["flow_id", "batch_id"], ["network_flows.id", "network_flows.batch_id"],
                             ondelete="RESTRICT", name="fk_prediction_flow_context"),
        ForeignKeyConstraint(["model_version_id", "task", "model_sha256"],
                             ["model_versions.id", "model_versions.task", "model_versions.artifact_sha256"],
                             ondelete="RESTRICT", name="fk_prediction_model_context"),
        ForeignKeyConstraint(["evaluation_run_id", "batch_id", "model_version_id"],
                             ["evaluation_runs.id", "evaluation_runs.batch_id", "evaluation_runs.model_version_id"],
                             ondelete="RESTRICT", name="fk_prediction_evaluation_context"),
        UniqueConstraint("prediction_key", name="uq_prediction_key"),
        CheckConstraint("output_score BETWEEN 0 AND 1", name="ck_prediction_score"),
        CheckConstraint(
            "(task = 'binary' AND decision_threshold IS NOT NULL AND decision_threshold BETWEEN 0 AND 1 "
            "AND class_scores IS NULL AND ((predicted_class = 'Attack' AND output_score >= decision_threshold) "
            "OR (predicted_class = 'Normal' AND output_score < decision_threshold))) OR "
            "(task = 'multiclass' AND decision_threshold IS NULL AND class_scores IS NOT NULL "
            "AND jsonb_typeof(class_scores) = 'object' AND class_scores ? predicted_class "
            "AND jsonb_typeof(class_scores -> predicted_class) = 'number' "
            "AND (class_scores ->> predicted_class)::double precision = output_score "
            "AND predicted_class IN (" + ", ".join(f"'{family}'" for family in ATTACK_FAMILIES) + "))",
            name="ck_prediction_task_output",
        ),
        Index("ix_predictions_flow", "flow_id"),
        Index("ix_predictions_model", "model_version_id"),
        Index("ix_predictions_evaluation", "evaluation_run_id"),
    )
    prediction_key: Mapped[UUID] = mapped_column(Uuid)
    flow_id: Mapped[UUID] = mapped_column(Uuid)
    batch_id: Mapped[UUID] = mapped_column(Uuid)
    model_version_id: Mapped[UUID] = mapped_column(Uuid)
    task: Mapped[str] = mapped_column(status("prediction_task", "binary", "multiclass"))
    model_sha256: Mapped[str] = mapped_column(String(64))
    evaluation_run_id: Mapped[UUID | None] = mapped_column(Uuid)
    output_score: Mapped[float] = mapped_column(Double)
    decision_threshold: Mapped[float | None] = mapped_column(Double)
    predicted_class: Mapped[str] = mapped_column(String(32))
    inference_details: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}")
    class_scores: Mapped[dict[str, float] | None] = mapped_column(JSONB(none_as_null=True))
    # Synchronize identity through relationships. PostgreSQL checks the explicitly supplied provenance.
    flow: Mapped[NetworkFlow] = relationship(
        primaryjoin="NetworkFlow.id == foreign(Prediction.flow_id)", back_populates="predictions",
    )
    model: Mapped[ModelVersion] = relationship(
        primaryjoin="ModelVersion.id == foreign(Prediction.model_version_id)", back_populates="predictions",
    )
    evaluation: Mapped[EvaluationRun | None] = relationship(viewonly=True)
    explanations: Mapped[list["Explanation"]] = relationship(back_populates="prediction", passive_deletes="all")
    alert: Mapped["Alert | None"] = relationship(back_populates="prediction", passive_deletes="all")


class Explanation(Identity, Base):
    __tablename__ = "explanations"
    __table_args__ = (
        digest("background_sha256"),
        CheckConstraint("jsonb_typeof(attributions) = 'array'", name="ck_explanation_attributions"),
        UniqueConstraint("prediction_id", "method", "explainer_version", "background_sha256", name="uq_explanation_method"),
    )
    prediction_id: Mapped[UUID] = mapped_column(ForeignKey("predictions.id", ondelete="RESTRICT"))
    method: Mapped[str] = mapped_column(String(40))
    explainer_version: Mapped[str] = mapped_column(String(80))
    background_sha256: Mapped[str] = mapped_column(String(64))
    target_class: Mapped[str] = mapped_column(String(32))
    attributions: Mapped[list[dict[str, Any]]] = mapped_column(JSONB)
    attribution_details: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}")
    prediction: Mapped[Prediction] = relationship(back_populates="explanations")


class Alert(Identity, Base):
    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alert_queue", "status", "created_at"),
        CheckConstraint("(prediction_id IS NOT NULL AND synthetic_flow_id IS NULL AND scenario_key IS NULL) OR "
                        "(prediction_id IS NULL AND synthetic_flow_id IS NOT NULL AND scenario_key IS NOT NULL)",
                        name="ck_alert_origin"),
    )
    prediction_id: Mapped[UUID | None] = mapped_column(ForeignKey("predictions.id", ondelete="RESTRICT"), unique=True)
    synthetic_flow_id: Mapped[UUID | None] = mapped_column(ForeignKey("network_flows.id", ondelete="RESTRICT"), index=True)
    scenario_key: Mapped[str | None] = mapped_column(String(80), unique=True)
    context: Mapped[str | None] = mapped_column(Text)
    title: Mapped[str] = mapped_column(String(180))
    severity: Mapped[str] = mapped_column(status("alert_severity", "low", "medium", "high", "critical"))
    status: Mapped[str] = mapped_column(status("alert_status", "new", "acknowledged", "under_investigation", "reviewed"),
                                         server_default="new")
    prediction: Mapped[Prediction | None] = relationship(back_populates="alert")
    synthetic_flow: Mapped[NetworkFlow | None] = relationship()
    investigation: Mapped["Investigation | None"] = relationship(back_populates="alert", passive_deletes="all")


class Investigation(Identity, Base):
    __tablename__ = "investigations"
    alert_id: Mapped[UUID] = mapped_column(ForeignKey("alerts.id", ondelete="RESTRICT"), unique=True)
    assigned_to_id: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    status: Mapped[str] = mapped_column(status("investigation_status", "open", "in_progress", "closed"), server_default="open")
    findings: Mapped[str | None] = mapped_column(Text)
    alert: Mapped[Alert] = relationship(back_populates="investigation")
    assigned_to: Mapped[User | None] = relationship()
    notes: Mapped[list["InvestigationNote"]] = relationship(back_populates="investigation", passive_deletes="all")


class InvestigationNote(Identity, Base):
    __tablename__ = "investigation_notes"
    __table_args__ = (
        CheckConstraint("length(btrim(body)) BETWEEN 1 AND 8000", name="ck_note_body"),
        Index("ix_note_timeline", "investigation_id", "created_at"),
    )
    investigation_id: Mapped[UUID] = mapped_column(ForeignKey("investigations.id", ondelete="RESTRICT"))
    author_id: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    body: Mapped[str] = mapped_column(Text)
    investigation: Mapped[Investigation] = relationship(back_populates="notes")
    author: Mapped[User | None] = relationship()


class ModelMetric(Identity, Base):
    __tablename__ = "model_metrics"
    __table_args__ = (
        UniqueConstraint("evaluation_run_id", "name", "scope", name="uq_metric_scope"),
        CheckConstraint("value > '-Infinity'::double precision AND value < 'Infinity'::double precision",
                        name="ck_metric_finite"),
        CheckConstraint("support IS NULL OR support >= 0", name="ck_metric_support"),
    )
    evaluation_run_id: Mapped[UUID] = mapped_column(ForeignKey("evaluation_runs.id", ondelete="RESTRICT"))
    name: Mapped[str] = mapped_column(String(80))
    scope: Mapped[str] = mapped_column(String(100), server_default="overall")
    value: Mapped[float] = mapped_column(Double)
    support: Mapped[int | None] = mapped_column(Integer)
    evaluation: Mapped[EvaluationRun] = relationship(back_populates="metrics")


class Report(Identity, Base):
    __tablename__ = "reports"
    __table_args__ = (
        digest("content_sha256"), UniqueConstraint("evaluation_run_id", "kind", "content_sha256", name="uq_report_content"),
        UniqueConstraint("investigation_id", "content_sha256", name="uq_case_report_content"),
        CheckConstraint("(evaluation_run_id IS NOT NULL AND investigation_id IS NULL AND content IS NULL) OR "
                        "(evaluation_run_id IS NULL AND investigation_id IS NOT NULL AND content IS NOT NULL "
                        "AND jsonb_typeof(content) = 'object')", name="ck_report_origin"),
    )
    evaluation_run_id: Mapped[UUID | None] = mapped_column(ForeignKey("evaluation_runs.id", ondelete="RESTRICT"))
    investigation_id: Mapped[UUID | None] = mapped_column(ForeignKey("investigations.id", ondelete="RESTRICT"))
    content: Mapped[dict[str, Any] | None] = mapped_column(JSONB(none_as_null=True))
    created_by_id: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    kind: Mapped[str] = mapped_column(status("report_kind", "technical", "metrics", "provenance"))
    content_sha256: Mapped[str] = mapped_column(String(64))
    artifact_reference: Mapped[str] = mapped_column(Text)
    evaluation: Mapped[EvaluationRun | None] = relationship(back_populates="reports")
    investigation: Mapped[Investigation | None] = relationship()
    created_by: Mapped[User | None] = relationship()


class AuditLog(Identity, Base):
    __tablename__ = "audit_logs"
    __table_args__ = (CheckConstraint("jsonb_typeof(details) = 'object'", name="ck_audit_details"),
                      Index("ix_audit_resource", "resource_type", "resource_id", "created_at"))
    actor_id: Mapped[UUID | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), index=True)
    request_id: Mapped[UUID] = mapped_column(Uuid, index=True)
    action: Mapped[str] = mapped_column(String(100))
    resource_type: Mapped[str] = mapped_column(String(80))
    resource_id: Mapped[UUID | None] = mapped_column(Uuid)
    outcome: Mapped[str] = mapped_column(status("audit_outcome", "success", "denied", "failure"))
    details: Mapped[dict[str, Any]] = mapped_column(JSONB, server_default="{}")
    actor: Mapped[User | None] = relationship()
