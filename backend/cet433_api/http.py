"""Request boundary, structured diagnostics, and error envelope."""

from contextvars import ContextVar
from http import HTTPStatus
import json
import logging
import time
from uuid import UUID, uuid4

from starlette.datastructures import Headers, MutableHeaders
from starlette.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

request_context: ContextVar[str | None] = ContextVar("request_id", default=None)
logger = logging.getLogger("cet433")


class JsonLogFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        return json.dumps({
            "time": self.formatTime(record, "%Y-%m-%dT%H:%M:%SZ"),
            "level": record.levelname, "event": record.getMessage(),
            "request_id": getattr(record, "request_id", request_context.get()),
            **{field: getattr(record, field) for field in ("method", "route", "status", "duration_ms", "error_type")
               if hasattr(record, field)},
        })

    converter = time.gmtime


def configure_logging(level: str) -> None:
    handler = logging.StreamHandler()
    handler.setFormatter(JsonLogFormatter())
    logger.handlers[:] = [handler]
    logger.setLevel(level)
    logger.propagate = False


def error_response(status: int, code: str, message: str, request_id: str,
                   headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"error": {"code": code, "message": message, "request_id": request_id}},
                        status_code=status, headers={**(headers or {}), "X-Request-ID": request_id})


def http_error_message(status: int) -> str:
    try:
        return HTTPStatus(status).phrase
    except ValueError:
        return "Request failed."


class RequestContext:
    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)
        candidate = headers.get("x-request-id", "")
        try:
            correlation_id = str(UUID(candidate)) if len(candidate) == 36 else str(uuid4())
        except ValueError:
            correlation_id = str(uuid4())
        scope.setdefault("state", {})["request_id"] = correlation_id
        token = request_context.set(correlation_id)
        start = time.monotonic()
        status = 500

        async def wrapped_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = correlation_id
            await send(message)

        try:
            await self.app(scope, receive, wrapped_send)
        finally:
            route = getattr(scope.get("route"), "path", None)
            logger.info("request_completed", extra={
                "method": scope["method"], "route": route, "status": 499 if scope["state"].get("disconnected") else status,
                "duration_ms": round((time.monotonic() - start) * 1000, 2),
            })
            request_context.reset(token)


class APICorsMiddleware(CORSMiddleware):
    def preflight_response(self, request_headers: Headers):
        response = super().preflight_response(request_headers)
        if response.status_code < 400:
            return response
        headers = {name: value for name, value in response.headers.items()
                   if name not in {"content-type", "content-length"}}
        return error_response(response.status_code, "CORS_DENIED", "CORS preflight was denied.",
                              request_context.get(), headers)


class RequestBodyLimit:
    def __init__(self, app: ASGIApp, max_body_bytes: int):
        self.app = app
        self.max_body_bytes = max_body_bytes

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        headers = Headers(scope=scope)

        async def reject(status: int, code: str, message: str) -> None:
            response = error_response(status, code, message, scope["state"]["request_id"])
            await response(scope, receive, send)

        lengths = headers.getlist("content-length")
        if lengths:
            declared = lengths[0]
            if len(lengths) != 1 or not declared.isascii() or not declared.isdecimal() or len(declared) > 20:
                await reject(400, "INVALID_REQUEST", "Invalid content length.")
                return
            if int(declared) > self.max_body_bytes:
                await reject(413, "REQUEST_TOO_LARGE", "Request body exceeds the configured limit.")
                return

        body = bytearray()
        while True:
            message = await receive()
            if message["type"] == "http.disconnect":
                scope["state"]["disconnected"] = True
                return
            chunk = message.get("body", b"")
            if len(body) + len(chunk) > self.max_body_bytes:
                await reject(413, "REQUEST_TOO_LARGE", "Request body exceeds the configured limit.")
                return
            body.extend(chunk)
            if not message.get("more_body"):
                break
        if lengths and int(lengths[0]) != len(body):
            await reject(400, "INVALID_REQUEST", "Invalid content length.")
            return

        sent = False

        async def replay_body():
            nonlocal sent
            if sent:
                return await receive()
            sent = True
            return {"type": "http.request", "body": bytes(body), "more_body": False}

        await self.app(scope, replay_body, send)
