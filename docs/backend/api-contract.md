# Local SOC API

Base URL `http://127.0.0.1:8080/api/v1`. Nginx proxies the API from the dashboard origin. The operational and research routes require `CET433_APP_MODE=local_demo` and a loopback host. Browser writes must come from the same origin. Identity tables remain available for a future milestone.

| Method | Path | Contract |
|---|---|---|
| GET | `/health/live`, `/health/ready` | Process health and database migration-head readiness |
| GET | `/docs`, `/openapi.json` | Swagger and OpenAPI when enabled |
| POST | `/flows/import?filename=…&dataset=…` | Raw UTF-8 `text/csv`, 1 MiB and 10,000 data rows maximum. Returns batch metadata |
| GET | `/flows` | Filter by `q`, `protocol`, or `batch_id`, with paging |
| GET | `/flows/{id}` | Ordered features, source row information and separate ground truth |
| GET | `/flows/template`, `/flows/export` | Synthetic example CSV or export matching the flow filters, up to 10,000 rows |
| GET | `/batches`, `/batches/{id}` | Import/synthetic batch provenance, status, and counts |
| POST | `/demo/seed` | Idempotently load the three labeled synthetic scenarios |
| GET | `/alerts`, `/alerts/{id}` | Alert list and detail. List filters `severity`, `status`, and `q` |
| PATCH | `/alerts/{id}` | Update severity and advance or reopen status |
| GET | `/investigations`, `/investigations/{id}` | Case listing or detail with notes and associated alert |
| POST | `/investigations` | Create a case from `alert_id` |
| PATCH | `/investigations/{id}` | Update status and/or findings |
| POST | `/investigations/{id}/notes` | Append a `body` string to an open or in-progress case |
| GET | `/reports`, `/reports/{id}/export` | List investigation snapshots or export one as JSON with `X-Content-SHA256` |
| POST | `/reports` | Materialize or reuse a snapshot for an `investigation_id` |
| GET | `/dashboard/summary`, `/dashboard/traffic`, `/dashboard/alerts`, `/dashboard/activity`, `/dashboard/system` | PostgreSQL counts and activity, service health, and configured model availability |
| GET | `/research/evaluations` | Five verified historical internal-validation model summaries |
| GET | `/models/{id}`, `/models/{id}/readiness` | Model registry and actual provider readiness when integrated |
| POST | `/models/{id}/predict`, `/models/{id}/predict-batch` | Typed feature scoring or batch scoring by flow UUIDs, up to 100 |
| GET, POST | `/models/{id}/predictions/{prediction_id}/explanation` | Retrieve persisted explanation or generate and persist one when a provider is configured |

All model-specific routes return `503 MODEL_UNAVAILABLE` for valid requests with the current provider. Dashboard model availability comes from that provider. Regular application errors return an `error` object with `code`, `message` and `request_id`. The response also contains `X-Request-ID`.

Paginated endpoints return `items`, `total`, `limit` and `offset`. Typical defaults are 20 results starting at offset 0, with a maximum page size of 100. Alerts advance new → acknowledged → under_investigation → reviewed. Reviewed alerts may reopen to under_investigation. Cases advance open → in_progress → closed. Closed cases may reopen to in_progress.

CSV accepts the exact 42 feature headers once each, in any order, and optional `id` plus paired `label`/`attack_cat`. Empty feature cells and the documented missing tokens `NA`, `N/A`, and `NULL` are stored as null. Numeric infinities, literal NaNs, fractional integers, malformed CSV, and invalid truth pairs are rejected. The derived model vector always uses the repository’s canonical order. The official test file name and known raw digest are blocked, and no data from the official test partition is part of the demonstration. Raw CSV export emits canonical order and escapes spreadsheet formula prefixes on categorical text.
