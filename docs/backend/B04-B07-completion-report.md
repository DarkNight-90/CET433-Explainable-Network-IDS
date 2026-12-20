# B04–B07 completion report

**Verdict** PASS for the local single-operator academic dashboard.

The connected SOC opens directly at **http://127.0.0.1:8080**. React runs behind Nginx, which proxies the FastAPI endpoints on the same origin. PostgreSQL and FastAPI use the private internal Docker network and publish no host ports. The existing dashboard was replaced for operational work, and the prior browser-only scenarios remain in the explicitly labeled Illustrative Walkthrough.

## Execution evidence

| Check | Result |
|---|---|
| Main Compose stack | PostgreSQL, FastAPI and Nginx healthy. Migration and historical catalog registration exited 0. Only the frontend port is published on IPv4 loopback |
| PostgreSQL migration | Existing application volume upgraded to `b0407_0002` without reset. A fresh isolated database applied `b0102_0001` and `b0407_0002`. `alembic check` found no schema drift |
| Backend | 57 tests passed on the fresh isolated PostgreSQL database, including ingestion, invalid inputs, holdout rejection, workflow transitions, report exports, historical consistency, and test-only binary and multiclass provider persistence |
| Frontend | Lint, TypeScript checking, and Vite production build passed. The lockfile update resolved two transitive development advisories. The final locked npm install reported zero advisories |
| Original browser regression | Chromium passed routing at 1440, 820, 390, and 320 px, including the guided walkthrough, its export, accessibility checks and console checks |
| Connected browser integration | Chromium verified direct dashboard entry, database connectivity, import of 13 synthetic flows, filtering, pagination, inspection, CSV export, severity and status changes, case findings, notes, report export, historical metrics and simulated API outage recovery. Responsive layout passed at 1440, 390 and 320 px, with axe checks at 1440 and 390 px |
| Restart persistence | Restarted the isolated PostgreSQL, FastAPI and Nginx containers. Rechecked the same batch digest, investigation findings, saved note and exported report SHA-256 through the API |
| Research | All 78 tests passed in the qualified CPython 3.13.18 environment |

The first flow search test exposed SQLAlchemy enum validation on the search pattern. Search now casts the enum column to text before parameterized comparison. A browser run also exposed an ambiguous severity field label, which now has an explicit accessible name. Both cases passed on rerun.

The verification screenshots are in `artifacts/generated/b04-b07/`:

- `cet433-dashboard-1440.png` and `cet433-dashboard-390.png`
- `cet433-investigation-desktop.png`
- `cet433-research-desktop.png`

These capture the isolated synthetic workspace. The main dashboard retains its existing data and is ready for operator imports. The isolated browser services were stopped after the persistence check, and their data volume was retained.

## Scope and model readiness

The existing 15 tables remain. Additive columns and constraints distinguish imported data, synthetic alerts, historical evaluation metadata, and provider-generated predictions. Reports are JSON snapshots. Data entry, review and operational history are limited to the local demonstration mode. Identity tables remain in place for a later authentication milestone.

All five Research Lab summaries were regenerated from the two hash-pinned original run manifests. They represent the frozen internal validation cohort and its recorded operating limitations. Actual model scoring remains unavailable and returns `503 MODEL_UNAVAILABLE`. Provider, persistence, explanation and alert integration paths were exercised with test-only providers. The official holdout stayed sealed, recovered joblib artifacts remained unexecuted, and Phase 1 evidence and existing Phase 2 work were preserved.

[API inventory](api-contract.md) · [Database changes and ERD](database-design.md) · [Startup and tests](deployment.md) · [Demonstration workflow](dashboard-integration.md)
