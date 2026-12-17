"""FastAPI application factory."""

from contextlib import asynccontextmanager
import logging

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException

from .api import router
from .config import Settings
from .db import Database
from .demo_api import router as demo_router
from .demo_errors import OperationError
from .http import APICorsMiddleware, RequestBodyLimit, RequestContext, configure_logging, error_response, http_error_message
from .remote_ml import RemoteProvider
from .providers import ModelUnavailable, UnavailableProvider
from .services import DatabaseUnavailable, InferenceService, ReadinessService

logger = logging.getLogger("cet433")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        database = Database(settings)
        app.state.settings = settings
        app.state.database = database
        app.state.readiness = ReadinessService(database)
        app.state.provider = RemoteProvider(settings.ml_url, settings.ml_timeout_sec) if settings.ml_url else UnavailableProvider()
        app.state.inference = InferenceService(app.state.provider)
        logger.info("application_started")
        try:
            yield
        finally:
            database.close()
            logger.info("application_stopped")

    app = FastAPI(title="CET433 IDS Backend", version="1.0.0", lifespan=lifespan,
                  openapi_url="/api/v1/openapi.json" if settings.docs_enabled else None,
                  docs_url="/api/v1/docs" if settings.docs_enabled else None,
                  swagger_ui_oauth2_redirect_url=None, redoc_url=None)
    app.add_middleware(RequestBodyLimit, max_body_bytes=settings.max_body_bytes)
    app.add_middleware(APICorsMiddleware, allow_origins=settings.cors_origins, allow_credentials=False,
                       allow_methods=["GET", "POST"], allow_headers=["Content-Type", "X-Request-ID"],
                       expose_headers=["X-Request-ID"])
    app.add_middleware(RequestContext)
    app.include_router(router)
    app.include_router(demo_router)

    @app.exception_handler(OperationError)
    async def operation_error(request: Request, exc: OperationError):
        return error_response(exc.status, exc.code, exc.message, request.state.request_id)

    @app.exception_handler(ModelUnavailable)
    async def model_unavailable(request: Request, exc: ModelUnavailable):
        return error_response(503, "MODEL_UNAVAILABLE", "No model is configured for inference.", request.state.request_id)

    @app.exception_handler(DatabaseUnavailable)
    async def database_unavailable(request: Request, exc: DatabaseUnavailable):
        return error_response(503, "DATABASE_NOT_READY", "The database is not ready.", request.state.request_id)

    @app.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, exc: RequestValidationError):
        return error_response(422, "VALIDATION_ERROR", "Request does not match the API schema.", request.state.request_id)

    @app.exception_handler(HTTPException)
    async def http_error(request: Request, exc: HTTPException):
        codes = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED"}
        return error_response(exc.status_code, codes.get(exc.status_code, "HTTP_ERROR"),
                              http_error_message(exc.status_code), request.state.request_id, exc.headers)

    @app.exception_handler(Exception)
    async def unexpected_error(request: Request, exc: Exception):
        logger.error("unexpected_api_error", extra={
            "error_type": type(exc).__name__, "request_id": request.state.request_id,
        })
        return error_response(500, "INTERNAL_ERROR", "The request could not be completed.", request.state.request_id)

    return app
