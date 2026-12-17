"""Enable local operations and distinguish synthetic, historical, and live data."""
from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB

revision = "b0407_0002"
down_revision = "b0102_0001"
branch_labels = None
depends_on = None


def upgrade():
    op.add_column("ingestion_batches", sa.Column("source_kind", sa.String(10), nullable=False, server_default="import"))
    op.create_check_constraint("ingestion_source_kind", "ingestion_batches", "source_kind IN ('import', 'synthetic', 'historical')")
    op.add_column("evaluation_runs", sa.Column("provenance", JSONB, nullable=False, server_default="{}"))
    op.alter_column("alerts", "prediction_id", nullable=True)
    op.add_column("alerts", sa.Column("synthetic_flow_id", sa.Uuid()))
    op.add_column("alerts", sa.Column("scenario_key", sa.String(80)))
    op.add_column("alerts", sa.Column("context", sa.Text()))
    op.create_foreign_key("fk_alert_synthetic_flow", "alerts", "network_flows", ["synthetic_flow_id"], ["id"], ondelete="RESTRICT")
    op.create_index("ix_alerts_synthetic_flow_id", "alerts", ["synthetic_flow_id"])
    op.create_unique_constraint("uq_alert_scenario", "alerts", ["scenario_key"])
    op.create_check_constraint("ck_alert_origin", "alerts",
                               "(prediction_id IS NOT NULL AND synthetic_flow_id IS NULL AND scenario_key IS NULL) OR "
                               "(prediction_id IS NULL AND synthetic_flow_id IS NOT NULL AND scenario_key IS NOT NULL)")
    op.add_column("investigations", sa.Column("findings", sa.Text()))
    op.alter_column("reports", "evaluation_run_id", nullable=True)
    op.add_column("reports", sa.Column("investigation_id", sa.Uuid()))
    op.add_column("reports", sa.Column("content", JSONB))
    op.create_foreign_key("fk_report_investigation", "reports", "investigations", ["investigation_id"], ["id"], ondelete="RESTRICT")
    op.create_unique_constraint("uq_case_report_content", "reports", ["investigation_id", "content_sha256"])
    op.create_check_constraint("ck_report_origin", "reports",
                               "(evaluation_run_id IS NOT NULL AND investigation_id IS NULL AND content IS NULL) OR "
                               "(evaluation_run_id IS NULL AND investigation_id IS NOT NULL AND content IS NOT NULL "
                               "AND jsonb_typeof(content) = 'object')")
    op.execute("GRANT SELECT ON ingestion_batches, network_flows, model_versions, predictions, explanations, alerts, "
               "investigations, investigation_notes, evaluation_runs, model_metrics, reports, audit_logs TO cet433_runtime")
    op.execute("GRANT INSERT ON ingestion_batches, network_flows, predictions, explanations, alerts, investigations, "
               "investigation_notes, reports, audit_logs TO cet433_runtime")
    op.execute("GRANT UPDATE (status, severity) ON alerts TO cet433_runtime")
    op.execute("GRANT UPDATE (status, findings) ON investigations TO cet433_runtime")


def downgrade():
    # Refuse destructive rollback when the new schema contains evidence.
    op.execute("""DO $$ BEGIN IF
        EXISTS (SELECT 1 FROM reports WHERE investigation_id IS NOT NULL) OR
        EXISTS (SELECT 1 FROM alerts WHERE synthetic_flow_id IS NOT NULL) OR
        EXISTS (SELECT 1 FROM investigations WHERE findings IS NOT NULL) OR
        EXISTS (SELECT 1 FROM ingestion_batches WHERE source_kind <> 'import') OR
        EXISTS (SELECT 1 FROM evaluation_runs WHERE provenance <> '{}'::jsonb)
        THEN RAISE EXCEPTION 'B04–B07 data must be preserved. Use a forward migration.'; END IF; END $$""")
    op.execute("REVOKE SELECT, INSERT ON ingestion_batches, network_flows, predictions, explanations, alerts, "
               "investigations, investigation_notes, reports, audit_logs FROM cet433_runtime")
    op.execute("REVOKE SELECT ON model_versions, evaluation_runs, model_metrics FROM cet433_runtime")
    op.execute("REVOKE UPDATE (status, severity) ON alerts FROM cet433_runtime")
    op.execute("REVOKE UPDATE (status, findings) ON investigations FROM cet433_runtime")
    op.drop_column("reports", "content")
    op.drop_column("reports", "investigation_id")
    op.alter_column("reports", "evaluation_run_id", nullable=False)
    op.drop_column("investigations", "findings")
    op.drop_column("alerts", "context")
    op.drop_column("alerts", "scenario_key")
    op.drop_column("alerts", "synthetic_flow_id")
    op.alter_column("alerts", "prediction_id", nullable=False)
    op.drop_column("evaluation_runs", "provenance")
    op.drop_column("ingestion_batches", "source_kind")
