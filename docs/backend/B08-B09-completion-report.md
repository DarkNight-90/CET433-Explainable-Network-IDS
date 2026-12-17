# B08/B09 completion report

| Milestone | Verdict |
|---|---|
| AI infrastructure integration | PASS |
| Fixture-based inference and explanation validation | PASS |
| Historical real-model activation | BLOCKED by missing firsthand producer custody confirmation |
| Real-model SHAP validation | BLOCKED until a trusted model is activated and evaluated |

The SOC dashboard remains at **http://127.0.0.1:8080**. PostgreSQL, Nginx, the CPython 3.12.13 API and the CPython 3.13.18 worker are healthy. The worker runs as UID 10002 on an internal network, with a read-only root and no host port. The original scientific lock digest matched. The default deployment includes no model mount or active model.

Five Stage A and Stage B binary models remain registered as historical evidence. The worker health check reports ready with zero active models. Inference requests at the backend return `503 MODEL_UNAVAILABLE` while the worker remains healthy. No real latency, predictions, alert rates, or attributions were produced.

## Executed checks

- **60 backend tests passed** against isolated PostgreSQL, including transactional fixture inference, duplicate prevention, binary positive-class explanation for a Normal prediction, multiclass result persistence, and timeout handling.
- **7 ML-worker tests passed** without networking outside the fixture container. Tests covered strict HTTP inputs, custody and handoff checks, binary ordering, canonical multiclass mapping, non-finite outputs, artifact digest rejection, native-format admission, Tree SHAP additivity and original-feature mapping. A hand-authored sklearn tree fixture measured **5.39 ms/row median** over 20 two-row batches. A hand-authored native LightGBM tree reconstructed its raw margin and matched sigmoid-transformed Attack scores. No fixture was fitted.
- **78 research tests passed** in the existing qualified environment. The ten canonical labels matched the training metadata declaration.
- Alembic advanced the existing schema to `b0809_0003`. The isolated database reported no pending migration operations.
- Frontend lint, type checking and the production build passed. Chromium passed the guided regression and connected SOC workflow. The AI browser suite verified a live five-row registry, unavailable states, selected-flow interaction, and responsive explanation charts with measured test-owned fixture responses.
- Stopping the isolated ML service left database-backed dashboard operations ready. The worker recovered to ready with zero active models. The isolated full-stack restart preserved the synthetic batch digest, case findings, notes and report hash.

The first worker tests exposed the missing native OpenMP library in the base image. The final image installs pinned libgomp and imports the scientific stack during readiness qualification. The browser and backend suites were rerun after correcting the render and positive-class validation checks.

Screenshots are in `artifacts/generated/b08-b09/`: `model-registry.png`, `explainability-unavailable.png`, `explainability-fixture-1440.png`, and `explainability-fixture-390.png`. The last two show test-owned fixture contributions only.

## Next research steps

Authenticate the original producer's evidence and perform independent replay before considering historical activation. Review the saved descriptive thresholds against the infeasible operating target. A newly trained deployment candidate requires a separately authorized experiment, a reviewed data-only native descriptor and reproducible validation. After trusted activation, measure real latency and check additivity, attribution stability, subgroup errors, and calibration on approved evaluation data. The official holdout stays reserved under its existing controls.

[Architecture](ml-service-architecture.md) · [Registry](model-registry.md) · [Endpoint contract](inference-api.md) · [Activation](model-activation.md) · [Explainability](explainability.md)
