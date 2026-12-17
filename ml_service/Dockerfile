FROM python:3.13.18-slim-bookworm@sha256:f0fa218d5b06f9b9235024fa061cde2cb141f726de52134471053d2d9b5324a3 AS runtime
WORKDIR /opt/cet433
ENV OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2 MPLBACKEND=Agg MPLCONFIGDIR=/tmp/cet433-mpl \
    PIP_DISABLE_PIP_VERSION_CHECK=1
RUN python -m venv /opt/ml
COPY ml_service/research.lock ml_service/api.lock ./ml_service/
RUN echo '6f5c33c4f2f84bdccb6c433aa11e3e73c9f6f3deccbd79339a5ba8f492414c68  ml_service/research.lock' | sha256sum -c - \
    && /opt/ml/bin/python -m pip install --no-cache-dir --require-hashes --only-binary=:all: -r ml_service/research.lock -r ml_service/api.lock \
    && /opt/ml/bin/python -m pip check
COPY ml_service/*.py ./ml_service/
COPY backend/cet433_api/__init__.py backend/cet433_api/features.py backend/cet433_api/schemas.py backend/cet433_api/historical_catalog.json ./backend/cet433_api/
COPY phase2/__init__.py phase2/evidence.py ./phase2/
COPY ids_utils.py environment_smoke.py colab_preflight.py colab_acceptance.py colab_snapshot.py m03_validation_audit.py model_artifact.py stage_a.py stage_b.py ./
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1=12.2.0-14+deb12u1 \
    && rm -rf /var/lib/apt/lists/*
USER 10002:10002
CMD ["/opt/ml/bin/python", "-EsPB", "ml_service/start.py"]

FROM runtime AS fixture-tests
COPY ml_service/tests/ ./ml_service/tests/
CMD ["/opt/ml/bin/python", "-EsB", "-m", "unittest", "discover", "-s", "ml_service/tests", "-v"]

FROM runtime AS production
