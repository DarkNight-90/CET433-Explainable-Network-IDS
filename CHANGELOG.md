# Changelog

## Proposed v2.0.0 · Phase 2 research prototype

- Added a FastAPI service and migrated PostgreSQL schema for flows, predictions, alerts, investigations, findings and persistent reports.
- Connected the React SOC dashboard to live APIs for CSV ingestion, model inventory, research evidence and analyst workflows.
- Added an isolated inference worker and read-only, digest-verified activation of native binary and ten-class LightGBM. The 22 controlled fits and frozen model selection precede this release.
- Added binary Tree SHAP with raw-margin additivity validation, per-feature contributions and cohort summaries.
- Added evidence recovery with historical artifact custody checks, reproducible training and deployment packaging, and a gated inference-only holdout evaluator with exact-feature novelty and cluster bootstrap reporting.
- Added PostgreSQL, worker, research, browser and evaluator validation. The corrected evaluator has synthetic integration evidence and awaits independent confirmation.
- Packaged a loopback-only Docker Compose deployment with pinned dependencies. Authentication is deferred. The official holdout is pending and the documented results are internal validation.
