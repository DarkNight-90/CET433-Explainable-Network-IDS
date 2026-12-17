# B01 backend architecture

The FastAPI application lives in `backend/cet433_api`. Its Docker image uses CPython 3.12 and the hash-pinned application requirements. The qualified CPython 3.13 research environment and the existing React and Streamlit applications retain their own runtimes and entry points.

```mermaid
flowchart LR
    UI["Browser or later reverse proxy"] --> API["FastAPI /api/v1"]
    API --> S["Readiness and inference services"]
    S --> R["Health repository"]
    S --> I["Unavailable inference provider"]
    R --> D["SQLAlchemy session and connection pool"]
    D --> P["Private PostgreSQL"]
    M["Alembic migration job"] --> P
```

- `config.py` validates environment settings. `main.py` owns application lifespan, route registration and exception translation.
- `http.py` assigns request UUIDs, writes JSON request logs, and limits declared and streamed request bodies. Logs contain the method, route template, response status and elapsed time.
- `api.py` handles the HTTP contract. `schemas.py` and `features.py` define wire types, including the ordered UNSW feature schema.
- `services.py` coordinates readiness and inference. `repositories.py` owns the readiness database query. `db.py` wraps each unit of work in a SQLAlchemy transaction that commits on success and rolls back on exceptions.
- `models.py` owns the ORM mapping. Versioned Alembic revisions own DDL. The backend is ready only when its restricted database identity can read the expected migration head.
- `providers.py` defines registration metadata lookup, readiness, binary and multiclass scoring, and explanations. The application factory always uses the unavailable provider. Model metadata and weights will require a separate trusted integration.

The browser has no operational data routes in B01/B02. The SOC website's scripted cases supplied the alert statuses and severity vocabulary. Case notes are durable database records for future authorized routes. IPs, wall-clock labels and other fictional presentation fields in the website do not become classifier features.

The local API binds to loopback. A future reverse proxy can join the edge network. PostgreSQL sits only on the internal data network. The development settings permit plaintext database transport on that network. Deployment settings require PostgreSQL hostname and certificate verification. The runtime role can read just the migration marker in the application schema. The migration role owns the database, and the bootstrap role is separate. [Docker Compose networking](https://docs.docker.com/compose/how-tos/networking) · [SQLAlchemy transaction management](https://docs.sqlalchemy.org/en/20/orm/session_transaction.html)
