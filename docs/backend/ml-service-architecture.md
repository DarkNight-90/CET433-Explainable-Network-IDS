# B08/B09 ML service architecture

```mermaid
flowchart LR
  Browser -->|loopback 8080| Nginx
  Nginx -->|internal app network| FastAPI["FastAPI · CPython 3.12.13"]
  FastAPI -->|internal database network| PostgreSQL
  FastAPI -->|private ml_private network| Worker["ML worker · CPython 3.13.18"]
  Approval["Optional read-only approved handoff"] --> Worker
```

The worker in `ml_service/` uses the original SHA-256-pinned scientific lock. An additional hash-pinned lock supplies Pydantic without changing the scientific pins. Startup verifies the original lock, exact CPython version, package versions, supported platform and scientific imports. The Debian runtime installs pinned libgomp for LightGBM. The worker owns all fitted preprocessing and model execution. FastAPI owns durable flow IDs, transaction boundaries, alerts, investigation links, and explanations.

The worker runs as UID 10002 with a read-only filesystem, a writable temporary directory, two CPU cores, a 1.5 GiB memory limit, bounded inputs and one synchronous request at a time. It publishes no host port and joins a network shared only with the backend. Normal startup mounts no model artifacts. A separately reviewed activation override binds the approved directory read-only. The local dashboard remains on `127.0.0.1:8080`.

The backend recognizes worker startup failures, invalid responses, and timeouts. Dashboard and database readiness remain independent so flow ingestion and SOC investigations continue during ML outages. All resources remain within the existing local demo mode.
