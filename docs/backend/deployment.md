# Local SOC deployment

Use Docker Engine 28 or newer with Docker Compose v2. Python 3.12.13, PostgreSQL 17.12, Node 24.22.2, and Nginx 1.28.2 container images are pinned by tag and digest. Python requirements and npm dependencies use lockfiles. The CPython 3.13 research environment is separate.

## First start

From the checkout root, generate private credentials once. The file is ignored by Git. If you already have the B01/B02 `.env`, reuse it so PostgreSQL keeps the original credentials.

```sh
python3 - <<'PY'
from pathlib import Path
import secrets
out = Path('.env')
if not out.exists():
    with out.open('x') as file:
        out.chmod(0o600)
        for line in Path('.env.example').read_text().splitlines():
            name, value = line.split('=', 1)
            file.write(f"{name}={secrets.token_hex(32) if value.startswith('REPLACE_') else value}\n")
PY
docker compose up --build --wait
curl --fail http://127.0.0.1:8080/api/v1/health/ready
```

Open **http://127.0.0.1:8080**. Nginx is the sole published service. It preserves the request URI when proxying `/api/` to FastAPI. PostgreSQL and the backend have no published host ports. The backend container runs as UID 10001 with a read-only filesystem and dropped capabilities. Nginx also runs unprivileged. Compose waits for PostgreSQL, applies Alembic and seeds verified historical metadata, then starts and checks the backend and frontend. [Docker localhost publishing](https://docs.docker.com/engine/network/port-publishing/) · [Nginx proxy directive](https://nginx.org/en/docs/http/ngx_http_proxy_module.html#proxy_pass)

`CET433_APP_MODE=local_demo` enables local routes without authentication. The application rejects that setting in the deployment environment and requires an empty CORS allowlist. Keep both Docker host binding and frontend Host allowlisting in place. This configuration is for one local operator. Keep it off public interfaces and external tunnels. It uses private-network PostgreSQL transport with separate bootstrap, migration and runtime credentials. A separately configured deployment requires verified database TLS and an authorization design.

Use `CET433_DASHBOARD_PORT` only if the default loopback port is occupied. The prior B01/B02 `CET433_PORT` is superseded. `docker compose stop` stops the stack. `docker compose down` preserves the named database volume unless volume removal is explicitly requested. Changing `.env` credentials after initialization requires coordinated PostgreSQL role rotation.

## Isolated validation

Docker test mode uses another database, network and volume. The browser profile publishes only `127.0.0.1:18080`. From the checkout root:

```sh
docker compose -f compose.test.yaml up -d --wait db-test
docker compose -f compose.test.yaml build test
docker compose -f compose.test.yaml run --rm test alembic upgrade head
docker compose -f compose.test.yaml run --rm test alembic check
docker compose -f compose.test.yaml run --rm test
docker compose -f compose.test.yaml --profile browser up -d --build --wait backend frontend
npm --prefix web ci
npm --prefix web run lint
npm --prefix web run typecheck
npm --prefix web run build
SOC_DEMO_URL=http://127.0.0.1:18080 npm --prefix web run test:browser
npm --prefix web run test:integration
docker compose -f compose.test.yaml --profile browser restart db-test backend frontend
docker compose -f compose.test.yaml --profile browser up -d --wait db-test backend frontend
npm --prefix web run test:integration -- --verify-persistence
docker compose -f compose.test.yaml --profile browser stop
```

Backend tests register the manifest catalog in the test database before browser use. Browser tests require Chrome or a Chromium-compatible executable via `CHROME_PATH`. Screenshots land in the ignored `artifacts/generated/b04-b07/` directory. Run the research suite independently:

```sh
MPLBACKEND=Agg OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 \
  artifacts/generated/p2-m01b/venv/bin/python -EsB -m unittest discover -s tests -q
```

## Private ML worker

Default startup also builds a CPython 3.13.18 worker on an internal network shared only with FastAPI. The scientific wheels are installed from the original hash-pinned lock; a separate API lock supplies Pydantic. The public-facing local URL remains `http://127.0.0.1:8080`. A ready worker may have zero available models. For optional explicitly reviewed activation, see [model activation](model-activation.md).

Run the ML fixtures with a test-only image:

```sh
docker build -f ml_service/Dockerfile --target fixture-tests -t cet433-ml-fixtures:b0809 .
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=96m cet433-ml-fixtures:b0809
mkdir -p artifacts/generated/b08-b09
docker run --rm --network none --read-only --tmpfs /tmp:rw,size=96m cet433-ml-fixtures:b0809 \
  /opt/ml/bin/python -EsB -m ml_service.tests.export_fixture > artifacts/generated/b08-b09/test-owned-fixture.json
npm --prefix web run test:ai
```

Use the existing test browser-profile startup commands before running the browser suite. The profile starts a private worker alongside the isolated test backend. The AI browser script captures the real unavailable state and checks chart rendering with network interception of the measured test-owned fixture results.

## Activate the locally trained research models

The default Compose stack starts the ML service without a model bundle. Request the controlled `CET433_Native_Deployment_v2.0.0.tar.gz` and its archive SHA-256 from the project maintainer through an authorized transfer. The release bundle contains only `deployment/` and its manifest digest. The handoff excludes datasets, historical artifacts, local configuration and database data. Refer to the [publisher's academic-use conditions](https://research.unsw.edu.au/projects/unsw-nb15-dataset) for dataset acquisition. Keep the existing private `.env` and PostgreSQL volume.

Verify the archive digest against the independently received checksum before extracting it into a new, empty directory under `artifacts/generated/final-native-001`. Existing operators can use their verified bundle in place.

```sh
sha256sum /path/to/CET433_Native_Deployment_v2.0.0.tar.gz
mkdir -p artifacts/generated/final-native-001
tar -xzf /path/to/CET433_Native_Deployment_v2.0.0.tar.gz -C artifacts/generated/final-native-001
(cd artifacts/generated/final-native-001 && sha256sum -c deployment.approval.sha256)
```

Verify the trusted release root independently as well. The expected SHA-256 of `deployment/deployment.json` is `810f79ca202a4120adedd07c5789a1732673742d671aedb2d2a53150175cae5c`. The worker verifies the native model, preprocessing, registration, parity and evidence digests transitively during activation. The [evaluation protocol](../B10-final-evaluation-protocol.md) links the frozen model identities.

From the repository root, point Compose at the native release bundle and read its approval digest:

```sh
export CET433_ML_RESEARCH_DIR="$PWD/artifacts/generated/final-native-001/deployment"
export CET433_ML_RESEARCH_BUNDLE_SHA256="$(cut -d' ' -f1 artifacts/generated/final-native-001/deployment.approval.sha256)"
```

For a fresh database, first run the [first-start procedure](#first-start) to initialize PostgreSQL and apply migrations. Register both model metadata records. Registration checks each descriptor digest and is safe to repeat when its identity is unchanged.

```sh
for task in binary multiclass; do
  registration="$CET433_ML_RESEARCH_DIR/$task/registration.json"
  registration_sha256="$(sha256sum "$registration" | cut -d' ' -f1)"
  docker compose -f compose.yaml -f compose.ml-research.yaml run --rm --no-deps -T migrate \
    python -m cet433_api.register_native --sha256 "$registration_sha256" < "$registration"
done
```

Start the complete system with the research overlay. The ML service stays on the private network and the browser remains at one loopback URL.

```sh
docker compose -f compose.yaml -f compose.ml-research.yaml up --build --wait
curl --fail http://127.0.0.1:8080/api/v1/health/ready
curl --fail http://127.0.0.1:8080/api/v1/model-inventory
```

Open **http://127.0.0.1:8080**. The Model Management page shows both active digests and validation metrics. Network flow analysis stores binary and multiclass predictions. Binary Tree SHAP explanations are available for persisted predictions. The binary threshold is explicitly marked research-only because the FPR target is infeasible. Model scores are not presented as calibrated confidence.

When the release bundle is unavailable, use the base deployment commands above. The service reports no active model and inference remains unavailable. To stop the activated system, run `docker compose -f compose.yaml -f compose.ml-research.yaml stop`. Stop commands preserve database data. The research bundle is ignored local output and must be preserved separately when moving the checkout.
