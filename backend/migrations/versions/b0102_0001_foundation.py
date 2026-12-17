"""Initial relational application schema."""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "b0102_0001"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table('model_versions',
    sa.Column('name', sa.String(length=120), nullable=False),
    sa.Column('version', sa.String(length=80), nullable=False),
    sa.Column('task', sa.Enum('binary', 'multiclass', name='model_task', native_enum=False, create_constraint=True), nullable=False),
    sa.Column('artifact_sha256', sa.String(length=64), nullable=False),
    sa.Column('artifact_reference', sa.Text(), nullable=False),
    sa.Column('training_dataset_sha256', sa.String(length=64), nullable=False),
    sa.Column('training_split_sha256', sa.String(length=64), nullable=False),
    sa.Column('feature_schema', sa.String(length=32), server_default='unsw-nb15-42-v1', nullable=False),
    sa.Column('status', sa.Enum('registered', 'ready', 'retired', name='model_status', native_enum=False, create_constraint=True), server_default='registered', nullable=False),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("artifact_sha256 ~ '^[0-9a-f]{64}$'", name='ck_artifact_sha256_sha256'),
    sa.CheckConstraint("feature_schema = 'unsw-nb15-42-v1'", name='ck_model_schema'),
    sa.CheckConstraint("training_dataset_sha256 ~ '^[0-9a-f]{64}$'", name='ck_training_dataset_sha256_sha256'),
    sa.CheckConstraint("training_split_sha256 ~ '^[0-9a-f]{64}$'", name='ck_training_split_sha256_sha256'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('id', 'task', 'artifact_sha256', name='uq_model_provenance'),
    sa.UniqueConstraint('name', 'version', 'task', name='uq_model_version')
    )
    op.create_table('roles',
    sa.Column('name', sa.String(length=40), nullable=False),
    sa.Column('description', sa.Text(), nullable=True),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('name')
    )
    op.create_table('users',
    sa.Column('role_id', sa.Uuid(), nullable=False),
    sa.Column('email', sa.String(length=254), nullable=False),
    sa.Column('password_hash', sa.Text(), nullable=False),
    sa.Column('status', sa.Enum('active', 'disabled', name='user_status', native_enum=False, create_constraint=True), server_default='active', nullable=False),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('email = lower(email) AND email = btrim(email)', name='ck_email_normalized'),
    sa.ForeignKeyConstraint(['role_id'], ['roles.id'], ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('email')
    )
    op.create_index(op.f('ix_users_role_id'), 'users', ['role_id'], unique=False)
    op.create_table('audit_logs',
    sa.Column('actor_id', sa.Uuid(), nullable=True),
    sa.Column('request_id', sa.Uuid(), nullable=False),
    sa.Column('action', sa.String(length=100), nullable=False),
    sa.Column('resource_type', sa.String(length=80), nullable=False),
    sa.Column('resource_id', sa.Uuid(), nullable=True),
    sa.Column('outcome', sa.Enum('success', 'denied', 'failure', name='audit_outcome', native_enum=False, create_constraint=True), nullable=False),
    sa.Column('details', postgresql.JSONB(astext_type=sa.Text()), server_default='{}', nullable=False),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("jsonb_typeof(details) = 'object'", name='ck_audit_details'),
    sa.ForeignKeyConstraint(['actor_id'], ['users.id'], ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_audit_logs_actor_id'), 'audit_logs', ['actor_id'], unique=False)
    op.create_index(op.f('ix_audit_logs_request_id'), 'audit_logs', ['request_id'], unique=False)
    op.create_index('ix_audit_resource', 'audit_logs', ['resource_type', 'resource_id', 'created_at'], unique=False)
    op.create_table('ingestion_batches',
    sa.Column('dataset_key', sa.String(length=120), nullable=False),
    sa.Column('source_name', sa.String(length=255), nullable=False),
    sa.Column('source_sha256', sa.String(length=64), nullable=False),
    sa.Column('feature_schema', sa.String(length=32), server_default='unsw-nb15-42-v1', nullable=False),
    sa.Column('status', sa.Enum('pending', 'complete', 'failed', name='ingestion_status', native_enum=False, create_constraint=True), server_default='pending', nullable=False),
    sa.Column('row_count', sa.Integer(), server_default='0', nullable=False),
    sa.Column('submitted_by_id', sa.Uuid(), nullable=True),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("feature_schema = 'unsw-nb15-42-v1'", name='ck_ingestion_schema'),
    sa.CheckConstraint("source_sha256 ~ '^[0-9a-f]{64}$'", name='ck_source_sha256_sha256'),
    sa.CheckConstraint('row_count >= 0', name='ck_ingestion_rows'),
    sa.ForeignKeyConstraint(['submitted_by_id'], ['users.id'], ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('dataset_key', 'source_sha256', name='uq_import_source')
    )
    op.create_index(op.f('ix_ingestion_batches_submitted_by_id'), 'ingestion_batches', ['submitted_by_id'], unique=False)
    op.create_table('refresh_sessions',
    sa.Column('user_id', sa.Uuid(), nullable=False),
    sa.Column('token_digest', sa.String(length=64), nullable=False),
    sa.Column('expires_at', sa.DateTime(timezone=True), nullable=False),
    sa.Column('revoked_at', sa.DateTime(timezone=True), nullable=True),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("token_digest ~ '^[0-9a-f]{64}$'", name='ck_token_digest_sha256'),
    sa.CheckConstraint('expires_at > created_at', name='ck_refresh_expires'),
    sa.CheckConstraint('revoked_at IS NULL OR revoked_at >= created_at', name='ck_refresh_revoked'),
    sa.ForeignKeyConstraint(['user_id'], ['users.id'], ondelete='CASCADE'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('token_digest')
    )
    op.create_index(op.f('ix_refresh_sessions_user_id'), 'refresh_sessions', ['user_id'], unique=False)
    op.create_table('evaluation_runs',
    sa.Column('run_key', sa.String(length=120), nullable=False),
    sa.Column('batch_id', sa.Uuid(), nullable=False),
    sa.Column('model_version_id', sa.Uuid(), nullable=False),
    sa.Column('split_sha256', sa.String(length=64), nullable=False),
    sa.Column('code_sha256', sa.String(length=64), nullable=False),
    sa.Column('environment_sha256', sa.String(length=64), nullable=False),
    sa.Column('status', sa.Enum('pending', 'running', 'complete', 'failed', name='evaluation_status', native_enum=False, create_constraint=True), server_default='pending', nullable=False),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("code_sha256 ~ '^[0-9a-f]{64}$'", name='ck_code_sha256_sha256'),
    sa.CheckConstraint("environment_sha256 ~ '^[0-9a-f]{64}$'", name='ck_environment_sha256_sha256'),
    sa.CheckConstraint("split_sha256 ~ '^[0-9a-f]{64}$'", name='ck_split_sha256_sha256'),
    sa.ForeignKeyConstraint(['batch_id'], ['ingestion_batches.id'], ondelete='RESTRICT'),
    sa.ForeignKeyConstraint(['model_version_id'], ['model_versions.id'], ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('id', 'batch_id', 'model_version_id', name='uq_eval_context'),
    sa.UniqueConstraint('run_key', name='uq_eval_run_key')
    )
    op.create_index(op.f('ix_evaluation_runs_batch_id'), 'evaluation_runs', ['batch_id'], unique=False)
    op.create_index(op.f('ix_evaluation_runs_model_version_id'), 'evaluation_runs', ['model_version_id'], unique=False)
    op.create_table('network_flows',
    sa.Column('batch_id', sa.Uuid(), nullable=False),
    sa.Column('row_number', sa.Integer(), nullable=False),
    sa.Column('source_row_id', sa.BigInteger(), nullable=True),
    sa.Column('dur', sa.Double(), nullable=True),
    sa.Column('proto', sa.String(length=32), nullable=True),
    sa.Column('service', sa.String(length=32), nullable=True),
    sa.Column('state', sa.String(length=32), nullable=True),
    sa.Column('spkts', sa.BigInteger(), nullable=True),
    sa.Column('dpkts', sa.BigInteger(), nullable=True),
    sa.Column('sbytes', sa.BigInteger(), nullable=True),
    sa.Column('dbytes', sa.BigInteger(), nullable=True),
    sa.Column('rate', sa.Double(), nullable=True),
    sa.Column('sttl', sa.BigInteger(), nullable=True),
    sa.Column('dttl', sa.BigInteger(), nullable=True),
    sa.Column('sload', sa.Double(), nullable=True),
    sa.Column('dload', sa.Double(), nullable=True),
    sa.Column('sloss', sa.BigInteger(), nullable=True),
    sa.Column('dloss', sa.BigInteger(), nullable=True),
    sa.Column('sinpkt', sa.Double(), nullable=True),
    sa.Column('dinpkt', sa.Double(), nullable=True),
    sa.Column('sjit', sa.Double(), nullable=True),
    sa.Column('djit', sa.Double(), nullable=True),
    sa.Column('swin', sa.BigInteger(), nullable=True),
    sa.Column('stcpb', sa.BigInteger(), nullable=True),
    sa.Column('dtcpb', sa.BigInteger(), nullable=True),
    sa.Column('dwin', sa.BigInteger(), nullable=True),
    sa.Column('tcprtt', sa.Double(), nullable=True),
    sa.Column('synack', sa.Double(), nullable=True),
    sa.Column('ackdat', sa.Double(), nullable=True),
    sa.Column('smean', sa.BigInteger(), nullable=True),
    sa.Column('dmean', sa.BigInteger(), nullable=True),
    sa.Column('trans_depth', sa.BigInteger(), nullable=True),
    sa.Column('response_body_len', sa.BigInteger(), nullable=True),
    sa.Column('ct_srv_src', sa.BigInteger(), nullable=True),
    sa.Column('ct_state_ttl', sa.BigInteger(), nullable=True),
    sa.Column('ct_dst_ltm', sa.BigInteger(), nullable=True),
    sa.Column('ct_src_dport_ltm', sa.BigInteger(), nullable=True),
    sa.Column('ct_dst_sport_ltm', sa.BigInteger(), nullable=True),
    sa.Column('ct_dst_src_ltm', sa.BigInteger(), nullable=True),
    sa.Column('is_ftp_login', sa.BigInteger(), nullable=True),
    sa.Column('ct_ftp_cmd', sa.BigInteger(), nullable=True),
    sa.Column('ct_flw_http_mthd', sa.BigInteger(), nullable=True),
    sa.Column('ct_src_ltm', sa.BigInteger(), nullable=True),
    sa.Column('ct_srv_dst', sa.BigInteger(), nullable=True),
    sa.Column('is_sm_ips_ports', sa.BigInteger(), nullable=True),
    sa.Column('ground_truth_label', sa.Integer(), nullable=True),
    sa.Column('ground_truth_family', sa.Enum('Normal', 'Analysis', 'Backdoor', 'DoS', 'Exploits', 'Fuzzers', 'Generic', 'Reconnaissance', 'Shellcode', 'Worms', name='flow_attack_family', native_enum=False, create_constraint=True), nullable=True),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("(ground_truth_label IS NULL AND ground_truth_family IS NULL) OR (ground_truth_label IS NOT NULL AND ground_truth_family IS NOT NULL AND ((ground_truth_label = 0 AND ground_truth_family = 'Normal') OR (ground_truth_label = 1 AND ground_truth_family <> 'Normal')))", name='ck_flow_ground_truth'),
    sa.CheckConstraint('row_number > 0', name='ck_flow_row_number'),
    sa.ForeignKeyConstraint(['batch_id'], ['ingestion_batches.id'], ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('batch_id', 'row_number', name='uq_batch_row'),
    sa.UniqueConstraint('id', 'batch_id', name='uq_flow_batch_identity')
    )
    op.create_table('model_metrics',
    sa.Column('evaluation_run_id', sa.Uuid(), nullable=False),
    sa.Column('name', sa.String(length=80), nullable=False),
    sa.Column('scope', sa.String(length=100), server_default='overall', nullable=False),
    sa.Column('value', sa.Double(), nullable=False),
    sa.Column('support', sa.Integer(), nullable=True),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("value > '-Infinity'::double precision AND value < 'Infinity'::double precision", name='ck_metric_finite'),
    sa.CheckConstraint('support IS NULL OR support >= 0', name='ck_metric_support'),
    sa.ForeignKeyConstraint(['evaluation_run_id'], ['evaluation_runs.id'], ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('evaluation_run_id', 'name', 'scope', name='uq_metric_scope')
    )
    op.create_table('predictions',
    sa.Column('prediction_key', sa.Uuid(), nullable=False),
    sa.Column('flow_id', sa.Uuid(), nullable=False),
    sa.Column('batch_id', sa.Uuid(), nullable=False),
    sa.Column('model_version_id', sa.Uuid(), nullable=False),
    sa.Column('task', sa.Enum('binary', 'multiclass', name='prediction_task', native_enum=False, create_constraint=True), nullable=False),
    sa.Column('model_sha256', sa.String(length=64), nullable=False),
    sa.Column('evaluation_run_id', sa.Uuid(), nullable=True),
    sa.Column('output_score', sa.Double(), nullable=False),
    sa.Column('decision_threshold', sa.Double(), nullable=True),
    sa.Column('predicted_class', sa.String(length=32), nullable=False),
    sa.Column('class_scores', postgresql.JSONB(none_as_null=True, astext_type=sa.Text()), nullable=True),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("(task = 'binary' AND decision_threshold IS NOT NULL AND decision_threshold BETWEEN 0 AND 1 AND class_scores IS NULL AND ((predicted_class = 'Attack' AND output_score >= decision_threshold) OR (predicted_class = 'Normal' AND output_score < decision_threshold))) OR (task = 'multiclass' AND decision_threshold IS NULL AND class_scores IS NOT NULL AND jsonb_typeof(class_scores) = 'object' AND class_scores ? predicted_class AND jsonb_typeof(class_scores -> predicted_class) = 'number' AND (class_scores ->> predicted_class)::double precision = output_score AND predicted_class IN ('Normal', 'Analysis', 'Backdoor', 'DoS', 'Exploits', 'Fuzzers', 'Generic', 'Reconnaissance', 'Shellcode', 'Worms'))", name='ck_prediction_task_output'),
    sa.CheckConstraint('output_score BETWEEN 0 AND 1', name='ck_prediction_score'),
    sa.ForeignKeyConstraint(['evaluation_run_id', 'batch_id', 'model_version_id'], ['evaluation_runs.id', 'evaluation_runs.batch_id', 'evaluation_runs.model_version_id'], name='fk_prediction_evaluation_context', ondelete='RESTRICT'),
    sa.ForeignKeyConstraint(['flow_id', 'batch_id'], ['network_flows.id', 'network_flows.batch_id'], name='fk_prediction_flow_context', ondelete='RESTRICT'),
    sa.ForeignKeyConstraint(['model_version_id', 'task', 'model_sha256'], ['model_versions.id', 'model_versions.task', 'model_versions.artifact_sha256'], name='fk_prediction_model_context', ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('prediction_key', name='uq_prediction_key')
    )
    op.create_index('ix_predictions_evaluation', 'predictions', ['evaluation_run_id'], unique=False)
    op.create_index('ix_predictions_flow', 'predictions', ['flow_id'], unique=False)
    op.create_index('ix_predictions_model', 'predictions', ['model_version_id'], unique=False)
    op.create_table('reports',
    sa.Column('evaluation_run_id', sa.Uuid(), nullable=False),
    sa.Column('created_by_id', sa.Uuid(), nullable=True),
    sa.Column('kind', sa.Enum('technical', 'metrics', 'provenance', name='report_kind', native_enum=False, create_constraint=True), nullable=False),
    sa.Column('content_sha256', sa.String(length=64), nullable=False),
    sa.Column('artifact_reference', sa.Text(), nullable=False),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("content_sha256 ~ '^[0-9a-f]{64}$'", name='ck_content_sha256_sha256'),
    sa.ForeignKeyConstraint(['created_by_id'], ['users.id'], ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['evaluation_run_id'], ['evaluation_runs.id'], ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('evaluation_run_id', 'kind', 'content_sha256', name='uq_report_content')
    )
    op.create_index(op.f('ix_reports_created_by_id'), 'reports', ['created_by_id'], unique=False)
    op.create_table('alerts',
    sa.Column('prediction_id', sa.Uuid(), nullable=False),
    sa.Column('title', sa.String(length=180), nullable=False),
    sa.Column('severity', sa.Enum('low', 'medium', 'high', 'critical', name='alert_severity', native_enum=False, create_constraint=True), nullable=False),
    sa.Column('status', sa.Enum('new', 'acknowledged', 'under_investigation', 'reviewed', name='alert_status', native_enum=False, create_constraint=True), server_default='new', nullable=False),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['prediction_id'], ['predictions.id'], ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('prediction_id')
    )
    op.create_index('ix_alert_queue', 'alerts', ['status', 'created_at'], unique=False)
    op.create_table('explanations',
    sa.Column('prediction_id', sa.Uuid(), nullable=False),
    sa.Column('method', sa.String(length=40), nullable=False),
    sa.Column('explainer_version', sa.String(length=80), nullable=False),
    sa.Column('background_sha256', sa.String(length=64), nullable=False),
    sa.Column('target_class', sa.String(length=32), nullable=False),
    sa.Column('attributions', postgresql.JSONB(astext_type=sa.Text()), nullable=False),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint("background_sha256 ~ '^[0-9a-f]{64}$'", name='ck_background_sha256_sha256'),
    sa.CheckConstraint("jsonb_typeof(attributions) = 'array'", name='ck_explanation_attributions'),
    sa.ForeignKeyConstraint(['prediction_id'], ['predictions.id'], ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('prediction_id', 'method', 'explainer_version', 'background_sha256', name='uq_explanation_method')
    )
    op.create_table('investigations',
    sa.Column('alert_id', sa.Uuid(), nullable=False),
    sa.Column('assigned_to_id', sa.Uuid(), nullable=True),
    sa.Column('status', sa.Enum('open', 'in_progress', 'closed', name='investigation_status', native_enum=False, create_constraint=True), server_default='open', nullable=False),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.ForeignKeyConstraint(['alert_id'], ['alerts.id'], ondelete='RESTRICT'),
    sa.ForeignKeyConstraint(['assigned_to_id'], ['users.id'], ondelete='SET NULL'),
    sa.PrimaryKeyConstraint('id'),
    sa.UniqueConstraint('alert_id')
    )
    op.create_index(op.f('ix_investigations_assigned_to_id'), 'investigations', ['assigned_to_id'], unique=False)
    op.create_table('investigation_notes',
    sa.Column('investigation_id', sa.Uuid(), nullable=False),
    sa.Column('author_id', sa.Uuid(), nullable=True),
    sa.Column('body', sa.Text(), nullable=False),
    sa.Column('id', sa.Uuid(), nullable=False),
    sa.Column('created_at', sa.DateTime(timezone=True), server_default=sa.text('now()'), nullable=False),
    sa.CheckConstraint('length(btrim(body)) BETWEEN 1 AND 8000', name='ck_note_body'),
    sa.ForeignKeyConstraint(['author_id'], ['users.id'], ondelete='SET NULL'),
    sa.ForeignKeyConstraint(['investigation_id'], ['investigations.id'], ondelete='RESTRICT'),
    sa.PrimaryKeyConstraint('id')
    )
    op.create_index(op.f('ix_investigation_notes_author_id'), 'investigation_notes', ['author_id'], unique=False)
    op.create_index('ix_note_timeline', 'investigation_notes', ['investigation_id', 'created_at'], unique=False)
    op.execute("GRANT SELECT ON alembic_version TO cet433_runtime")


def downgrade() -> None:
    op.drop_table('investigation_notes')
    op.drop_table('investigations')
    op.drop_table('explanations')
    op.drop_table('alerts')
    op.drop_table('reports')
    op.drop_table('predictions')
    op.drop_table('model_metrics')
    op.drop_table('network_flows')
    op.drop_table('evaluation_runs')
    op.drop_table('refresh_sessions')
    op.drop_table('ingestion_batches')
    op.drop_table('audit_logs')
    op.drop_table('users')
    op.drop_table('roles')
    op.drop_table('model_versions')
    op.execute("REVOKE SELECT ON alembic_version FROM cet433_runtime")
