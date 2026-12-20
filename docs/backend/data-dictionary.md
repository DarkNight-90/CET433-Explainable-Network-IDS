# B02 data dictionary

All 15 application tables have a UUID primary key `id` and a timezone-aware `created_at` with a PostgreSQL current-time default. The ORM generates UUIDs. Database sessions use UTC. Fields listed as optional below accept SQL NULL. Other fields are required, with database defaults where stated. Digests are lowercase SHA-256 hex strings where directly checked. Prediction model digests are enforced through the referenced model version.

| Table | Fields besides common columns | Keys, controls and indexes |
|---|---|---|
| `roles` | `name` varchar(40), optional `description` text | Unique name |
| `users` | `role_id` UUID, `email` varchar(254), `password_hash` text, `status` | Unique lowercase trimmed email. Status active or disabled. Role indexed and restricted on delete |
| `refresh_sessions` | `user_id` UUID, `token_digest` varchar(64), `expires_at`, optional `revoked_at` timestamptz | Unique digest. Expiry after creation and revocation at or after creation. User indexed and cascades on delete |
| `ingestion_batches` | `dataset_key` varchar(120), `source_name` varchar(255), `source_sha256` varchar(64), `feature_schema` varchar(32), `status`, `row_count` integer, optional `submitted_by_id` UUID | Unique dataset and source digest. Schema fixed to UNSW v1. Status pending, complete, or failed. Nonnegative rows. Submitter indexed and set null on delete |
| `network_flows` | `batch_id` UUID, `row_number` integer, optional `source_row_id` bigint, 42 nullable feature columns below, optional `ground_truth_label` integer and `ground_truth_family` | Positive ordinal unique per batch. The two truth fields are jointly absent or consistent with Normal (0) and attack families (1). Batch is restricted on delete. The flow and batch composite key supports prediction integrity |
| `model_versions` | `name` varchar(120), `version` varchar(80), `task`, `artifact_sha256`, `artifact_reference` text, `training_dataset_sha256`, `training_split_sha256`, `feature_schema`, `status` | Task binary or multiclass. Status registered, ready, or retired. Unique name, version and task. Composite model identity includes task and digest |
| `evaluation_runs` | `run_key` varchar(120), `batch_id` and `model_version_id` UUIDs, `split_sha256`, `code_sha256`, `environment_sha256`, `status` | Unique run key. Status pending, running, complete, or failed. Batch and model indexed and restricted on delete. Composite identity binds predictions to their evaluation |
| `predictions` | `prediction_key`, `flow_id`, `batch_id`, `model_version_id` UUIDs, optional `evaluation_run_id` UUID, `task`, `model_sha256`, `output_score` double, optional `decision_threshold` double, `predicted_class` varchar(32), optional `class_scores` JSONB | Unique prediction key. Score in [0,1]. Binary class agrees with threshold. Multiclass requires the winning family entry in the score object. Flow, model and evaluation indexed and restricted on delete |
| `explanations` | `prediction_id` UUID, `method` varchar(40), `explainer_version` varchar(80), `background_sha256`, `target_class` varchar(32), `attributions` JSONB | Attribution array. Unique prediction, method, explainer version and background digest. Prediction restricted on delete |
| `alerts` | `prediction_id` UUID, `title` varchar(180), `severity`, `status` | Unique prediction, restricted on delete. Severity low, medium, high, or critical. Status new, acknowledged, under_investigation, or reviewed. Queue index on status and creation timestamp |
| `investigations` | `alert_id` UUID, optional `assigned_to_id` UUID, `status` | Unique alert, restricted on delete. Assignee indexed and set null on delete. Status open, in_progress, or closed |
| `investigation_notes` | `investigation_id` UUID, optional `author_id` UUID, `body` text | Trimmed body length 1–8,000. Timeline index on investigation and creation timestamp. Investigation restricted, author indexed and set null |
| `model_metrics` | `evaluation_run_id` UUID, `name` varchar(80), `scope` varchar(100), `value` double, optional `support` integer | Unique run, name and scope. Scope defaults to overall. Finite value and nonnegative support. Run restricted on delete |
| `reports` | `evaluation_run_id` UUID, optional `created_by_id` UUID, `kind`, `content_sha256`, `artifact_reference` text | Kind technical, metrics, or provenance. Unique run, kind and digest. Run restricted. Creator indexed and set null |
| `audit_logs` | optional `actor_id` UUID, `request_id` UUID, `action` varchar(100), `resource_type` varchar(80), optional `resource_id` UUID, `outcome`, `details` JSONB | Outcome success, denied, or failure. Details object defaults to empty. Request and actor indexes and resource timeline index. Actor set null. Resource reference is historical and can outlive its target |

## Ordered network-flow input fields

The JSON request requires all 42 keys. Values may be null to represent missing measurements. Incoming integer fields are strict signed 64-bit values, floats must be finite, and categories are trimmed nonblank strings with a 32-character limit. The storage table places these columns in the same relative order.

| Position | Feature | PostgreSQL type |
|---:|---|---|
| 1 | `dur` | double precision |
| 2 | `proto` | varchar(32) |
| 3 | `service` | varchar(32) |
| 4 | `state` | varchar(32) |
| 5 | `spkts` | bigint |
| 6 | `dpkts` | bigint |
| 7 | `sbytes` | bigint |
| 8 | `dbytes` | bigint |
| 9 | `rate` | double precision |
| 10 | `sttl` | bigint |
| 11 | `dttl` | bigint |
| 12 | `sload` | double precision |
| 13 | `dload` | double precision |
| 14 | `sloss` | bigint |
| 15 | `dloss` | bigint |
| 16 | `sinpkt` | double precision |
| 17 | `dinpkt` | double precision |
| 18 | `sjit` | double precision |
| 19 | `djit` | double precision |
| 20 | `swin` | bigint |
| 21 | `stcpb` | bigint |
| 22 | `dtcpb` | bigint |
| 23 | `dwin` | bigint |
| 24 | `tcprtt` | double precision |
| 25 | `synack` | double precision |
| 26 | `ackdat` | double precision |
| 27 | `smean` | bigint |
| 28 | `dmean` | bigint |
| 29 | `trans_depth` | bigint |
| 30 | `response_body_len` | bigint |
| 31 | `ct_srv_src` | bigint |
| 32 | `ct_state_ttl` | bigint |
| 33 | `ct_dst_ltm` | bigint |
| 34 | `ct_src_dport_ltm` | bigint |
| 35 | `ct_dst_sport_ltm` | bigint |
| 36 | `ct_dst_src_ltm` | bigint |
| 37 | `is_ftp_login` | bigint |
| 38 | `ct_ftp_cmd` | bigint |
| 39 | `ct_flw_http_mthd` | bigint |
| 40 | `ct_src_ltm` | bigint |
| 41 | `ct_srv_dst` | bigint |
| 42 | `is_sm_ips_ports` | bigint |

## B04–B07 extensions

| Table | Additional or changed fields |
|---|---|
| `ingestion_batches` | `source_kind` is import, synthetic, or historical. Historical records have zero materialized rows |
| `evaluation_runs` | `provenance` JSONB stores the original manifest hash, experiment, confusion counts, operating point and validation support |
| `alerts` | `prediction_id` is nullable. A synthetic alert has unique `scenario_key`, `synthetic_flow_id`, and optional `context`. An exclusive origin check prevents mixed synthetic and prediction provenance |
| `investigations` | Nullable `findings` text records the saved analyst assessment |
| `reports` | `evaluation_run_id` is nullable. A case report has `investigation_id` and a JSONB `content` snapshot. The combination of case ID and snapshot SHA-256 is unique |

Synthetic alerts and case report references use foreign keys with `RESTRICT`. Local demo rows keep user references null. Reports have a stored content digest and are exported as deterministic JSON.
