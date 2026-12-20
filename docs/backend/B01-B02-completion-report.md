# B01/B02 completion report

**Verdict** PASS for the local backend and PostgreSQL foundation.

The development stack runs on `feature/phase2-completion` from repository HEAD `70c7279b618d5c44370ecb1d3ce3d98df4873ef4`. B01/B02 changes are local working-tree additions under `backend/` and `docs/backend/`, plus `compose.yaml`, `compose.test.yaml`, `.env.example`, and a root README section. Existing Phase 2 work and the Phase 1 publication were preserved. The private `.env` was generated with six distinct values and is ignored by Git.

## Executed checks

| Check | Observed result |
|---|---|
| Application runtime | CPython 3.12.13. Both hash-pinned image builds passed `pip check` |
| Development containers | FastAPI and PostgreSQL 17.12 healthy. Migration service exited 0 |
| Networking and process identity | API published only on `127.0.0.1:8010`. PostgreSQL had no host port. `cet433-backend_data` was internal. Backend ran as UID/GID 10001 |
| Live API smoke checks | Liveness, readiness, Swagger and OpenAPI returned HTTP 200 on loopback. Investigation route returned HTTP 404. A valid synthetic prediction request returned HTTP 503 with `MODEL_UNAVAILABLE` and a matching request UUID |
| Migration | Applied `b0102_0001` to the development schema and the clean `cet433_test` database. Test `alembic check` reported no new upgrade operations |
| Schema and permission verification | Verified all 15 domain tables and `alembic_version`. Checked ordered feature columns, PostgreSQL keys, constraints, and queue index. Verified the runtime role could read the revision and received SQLSTATE 42501 for operational reads, schema creation and revision deletion |
| Restart persistence | Synthetic batch `3d7ee079-8684-495e-ba33-63a6964eef0c` survived the test container restart. PostgreSQL postmaster startup changed from 18:35:55 UTC to 18:44:08 UTC on 2026-12-13 |
| Backend suite | 43 tests passed in the isolated Compose suite, covering startup, settings, CORS, request limits, error envelopes, PostgreSQL connectivity, migrations, uniqueness, relationships, provenance constraints and rollback |
| Research suite | All 78 tests passed under the qualified CPython 3.13.18 research environment |

The initial migration run caught an unqualified type name in rendered JSONB declarations. The transaction rolled back and the corrected migration applied without resetting either database. Integration tests also exposed that the ORM could synchronize multiple provenance columns when assigning a model relationship. The final mapping synchronizes only the identity column, allowing PostgreSQL to reject conflicting explicit provenance. Both failing cases passed on rerun.

## Scope and next milestone

The application retained the exact 42-feature UNSW-NB15 input order and keeps ground truth outside inference inputs. No model files or official test data were loaded. Historical model replay remains gated on the original producer's custody attestation. Operational routes remain disabled, and the backend database role has no operational table privileges. The deployment configuration is local, with verified database TLS reserved for a separately configured deployment.

For B03, implement account lifecycle, password hashing and login, short-lived access credentials, rotating hashed refresh sessions with revocation, and role-based authorization. Add cross-user access and audit tests before granting narrow table permissions or opening flow and investigation routes.

[Architecture](architecture.md) · [Schema and ERD](database-design.md) · [Data dictionary](data-dictionary.md) · [API contract](api-contract.md) · [Startup, shutdown and test commands](deployment.md)
