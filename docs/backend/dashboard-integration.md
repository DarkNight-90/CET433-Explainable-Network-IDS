# Local SOC dashboard integration

URL **http://127.0.0.1:8080**. The root opens the connected SOC Dashboard. Its four workspace views read through a typed same-origin API client. Fetches are canceled when their view or filters change. A failed backend connection, failed database readiness, and an unavailable model each have separate UI states.

1. Open **Network flows** and select **Download synthetic CSV**. Upload the downloaded file with a dataset key. Select the batch to see its hash and row count, filter by protocol or search terms, inspect a row, and use **CSV export** for the matching inventory.
2. In **Overview**, select **Load synthetic scenarios**. This is safe to repeat. PostgreSQL stores three scenarios, each with an explicitly synthetic alert and no prediction output.
3. Open **Alerts & investigations**, select a synthetic alert, set its severity, and walk through the status actions. Create an investigation, save findings and append a note.
4. Generate a report in the case. Download it immediately or from the **Reports** view. The JSON is a stored snapshot and its export carries the snapshot SHA-256 as a response header.
5. Open **ML Research Lab**. Compare all five Stage A and Stage B historical results and their recorded confusion matrices. The database-backed view states the 0.5 cutoff, internal validation origin and operating infeasibility recorded by the original manifests.

The earlier walkthrough remains available as **Illustrative Walkthrough** and uses clearly labeled session-only examples. The connected SOC Dashboard owns persistent operational records. The application uses no login or credentials for the operator. Audit records use a request UUID and a local-operator label with no user identity attached.

CSV ingestion and dashboard aggregation run with the real PostgreSQL database. In the default configuration the active model provider reports no ready models. Historical registration and synthetic alert generation do not increase the live prediction count. Batch scoring, prediction storage, explanation persistence and model-origin alerts have service-level integration tests with test-owned fixtures. Actual model execution remains pending a trusted registered model and authenticated historical artifact custody for replay.
