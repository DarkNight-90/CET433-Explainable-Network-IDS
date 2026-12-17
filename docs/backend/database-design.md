# B02 PostgreSQL schema and ERD

The diagram reflects the PostgreSQL foreign keys in Alembic revision `b0102_0001`. Dashed lines indicate non-identifying relationships. A nullable relationship, such as the actor on an audit record, permits retention after user removal.

```mermaid
erDiagram
    ROLES ||..o{ USERS : assigns
    USERS ||..o{ REFRESH_SESSIONS : owns
    USERS o|..o{ INGESTION_BATCHES : submits
    INGESTION_BATCHES ||..o{ NETWORK_FLOWS : contains
    INGESTION_BATCHES ||..o{ EVALUATION_RUNS : supplies
    MODEL_VERSIONS ||..o{ EVALUATION_RUNS : evaluates
    NETWORK_FLOWS ||..o{ PREDICTIONS : scores
    MODEL_VERSIONS ||..o{ PREDICTIONS : produces
    EVALUATION_RUNS o|..o{ PREDICTIONS : contextualizes
    PREDICTIONS ||..o{ EXPLANATIONS : explains
    PREDICTIONS ||..o| ALERTS : triggers
    ALERTS ||..o| INVESTIGATIONS : opens
    USERS o|..o{ INVESTIGATIONS : handles
    INVESTIGATIONS ||..o{ INVESTIGATION_NOTES : records
    USERS o|..o{ INVESTIGATION_NOTES : authors
    EVALUATION_RUNS ||..o{ MODEL_METRICS : measures
    EVALUATION_RUNS ||..o{ REPORTS : documents
    USERS o|..o{ REPORTS : produces
    USERS o|..o{ AUDIT_LOGS : performs
```

## Data integrity

- Imports are unique by dataset key and source SHA-256. The ordinal is unique within a batch. Exact repeated feature vectors remain valid distinct rows, as in the research contract.
- A prediction's composite flow key enforces its batch. Its composite model key enforces task and model digest. Its optional evaluation key must match both batch and model. Each prediction has a unique caller-supplied UUID for idempotency. One alert may attach to a prediction and one investigation may attach to an alert.
- Binary predictions store attack probability and the applied threshold, and the database checks decision consistency under score ≥ threshold. Multiclass predictions store the winning family and score plus a JSONB score map whose winning entry must match. Full score-vector probability validation belongs at the provider boundary when a real provider is integrated.
- Explanations bind to a prediction and record the target, method, explainer version and background digest. JSONB stores variable-size attribution lists. Audit details use JSONB for event-specific descriptive keys. Inputs, labels, thresholds, and aggregate metrics use ordinary relational columns.
- Provenance and evidence relationships use `RESTRICT`. User attribution uses `SET NULL` where retained records survive user removal. Refresh sessions use `CASCADE` from the owning user. ORM relationships defer those deletions to PostgreSQL.
- The database contains artifact references and digests. Model binaries stay outside it. No database artifacts are loaded for inference in this milestone.

The feature contract derives from the checked-in dataset manifest and the ordered exclusion of `id`, `label`, and `attack_cat`. [Dataset manifest](../../data/dataset_manifest.json) · [ORM](../../backend/cet433_api/models.py) · [Migration](../../backend/migrations/versions/b0102_0001_foundation.py) · [Data dictionary](data-dictionary.md)

## B04–B07 additive revision

Revision `b0407_0002` retains the 15 tables and extends the existing model. It adds `ingestion_batches.source_kind` to distinguish imported flows, built-in synthetic flows and historical cohort metadata. The registered historical cohort has zero materialized flow rows. Evaluation rows attach the original manifest hash, experiment ID, recorded confusion counts and operating limits. Six model metrics per evaluation are stored in `model_metrics`.

The new relationships are shown below. For every alert, the database requires either a prediction or a synthetic scenario key and synthetic flow. For every report, the database requires either a historical evaluation reference or an investigation and JSON snapshot. Case findings and note texts live in the case records and the snapshot represents their state when exported.

```mermaid
erDiagram
    NETWORK_FLOWS o|..o{ ALERTS : synthetic_subject
    PREDICTIONS o|..o| ALERTS : model_origin
    ALERTS ||..o| INVESTIGATIONS : opens
    INVESTIGATIONS ||..o{ INVESTIGATION_NOTES : contains
    INVESTIGATIONS o|..o{ REPORTS : snapshots
    EVALUATION_RUNS o|..o{ REPORTS : historical_origin
    EVALUATION_RUNS ||..o{ MODEL_METRICS : records
```

The application preserves caller-provided provenance through explicit keys. Duplicate CSV bytes within a dataset return 409 and leave the original import intact. Report generation deduplicates identical case snapshots by digest, and renders the same canonical JSON bytes when exported. Audit rows record the action, request UUID and target, with a null user reference and a local operator label.
