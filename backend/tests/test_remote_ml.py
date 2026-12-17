import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from socket import timeout
from threading import Thread
from unittest.mock import patch
from uuid import uuid4

import pytest

from cet433_api.demo_errors import OperationError
from cet433_api.providers import ModelUnavailable
from cet433_api.remote_ml import RemoteProvider


def test_http_worker_communication_and_service_recovery():
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == "/health/ready":
                code, result = 200, {"status": "ready", "models_available": 0}
            else:
                code, result = 200, {"items": []}
            body = json.dumps(result).encode()
            self.send_response(code)
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
        runner = Thread(target=server.serve_forever, daemon=True)
        runner.start()
        provider = RemoteProvider(f"http://127.0.0.1:{server.server_port}", 1)
        try:
            assert provider.health()["status"] == "ready"
            assert provider.available_models() == ()
            with pytest.raises(ModelUnavailable):
                provider.registered_model(uuid4())
            with patch.object(provider.opener, "open", side_effect=timeout()):
                with pytest.raises(OperationError) as failure:
                    provider.health()
                assert failure.value.status == 504 and failure.value.code == "ML_SERVICE_TIMEOUT"
            assert provider.health()["status"] == "ready"
        finally:
            server.shutdown()
            runner.join()
