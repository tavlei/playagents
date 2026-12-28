"""Loopback-only Studio HTTP service."""

import json
import secrets
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .studio_runs import Studio, template

__all__ = ["Studio", "serve", "server", "template"]


def server(studio, port):
    token = secrets.token_urlsafe(24)
    instance = secrets.token_hex(8)

    class Handler(BaseHTTPRequestHandler):
        timeout = 10

        def send(self, status, data, mime="application/json; charset=utf-8", **headers):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            if status != 304:
                self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cross-Origin-Resource-Policy", "same-origin")
            self.send_header("Referrer-Policy", "no-referrer")
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)

        def allowed(self):
            host = f"127.0.0.1:{self.server.server_port}"
            return (
                self.headers.get("Host") == host
                and self.headers.get("Origin") in (None, "http://" + host)
                and self.headers.get("Sec-Fetch-Site") in (None, "none", "same-origin")
            )

        def do_GET(self):
            navigation = (
                self.path == "/"
                and self.headers.get("Sec-Fetch-Mode") == "navigate"
                and self.headers.get("Sec-Fetch-Dest") == "document"
                and self.headers.get("Host") == f"127.0.0.1:{self.server.server_port}"
            )
            if not navigation and not self.allowed():
                return self.send_error(403)
            if self.path == "/":
                return self.send(
                    200,
                    template().replace("__TOKEN__", token).encode(),
                    "text/html; charset=utf-8",
                )
            if self.path == "/session":
                return self.send(200, json.dumps({"instance": instance}).encode())
            if self.path == "/runs":
                with studio.lock:
                    version = f'"{instance}-{studio.revision}"'
                    unchanged = self.headers.get("If-None-Match") == version
                    rows = list(studio.runs.values())
                if unchanged:
                    return self.send(304, b"", ETag=version)
                return self.send(
                    200, json.dumps(rows, allow_nan=False).encode(), ETag=version
                )
            parts = self.path.split("/")
            if len(parts) == 4 and parts[1] == "files":
                key, name = parts[2:]
                file = studio.artifact(key, name)
                if file is not None:
                    try:
                        payload = file.read_bytes()
                    except OSError:
                        return self.send_error(404)
                    return self.send(
                        200,
                        payload,
                        "application/octet-stream",
                        **{
                            "Content-Disposition": f'attachment; filename="{key[:8]}-{name}"'
                        },
                    )
            self.send_error(404)

        def do_POST(self):
            if not self.allowed() or self.headers.get("X-Studio") != token:
                return self.send_error(403)
            try:
                length = int(self.headers.get("Content-Length", "0"))
                maximum = 8192 if self.path == "/imitate" else 1024
                if not 0 < length <= maximum:
                    raise ValueError("Invalid payload size")
                payload = json.loads(self.rfile.read(length))
                if not isinstance(payload, dict):
                    raise TypeError
                if self.path == "/train":
                    key = studio.start(**payload)
                elif self.path == "/imitate":
                    key = studio.teach(**payload)
                elif self.path == "/extend":
                    key = studio.extend(**payload)
                elif self.path == "/pause":
                    key = studio.pause(**payload)
                elif self.path == "/cancel":
                    key = studio.stop(**payload)
                else:
                    return self.send_error(404)
                self.send(200, json.dumps(key).encode())
            except ValueError as exc:
                self.send(400, json.dumps(str(exc)).encode())
            except (TypeError, KeyError, RecursionError, OverflowError):
                self.send(400, b'"Invalid experiment parameters"')
            except (RuntimeError, OSError):
                self.send(409, b'"Cannot access this run. Check the Studio folder."')

        def log_message(self, *args):
            pass

    http = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    http.studio_instance = instance
    return http


def serve(folder, port=8765, *, open_browser=False):
    from .studio_session import session

    if not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    with session(folder, open_browser) as announce:
        if announce is None:
            return
        studio = Studio(folder)
        with server(studio, port) as http:
            announce(http)
            try:
                http.serve_forever()
            except KeyboardInterrupt:
                if studio.worker and studio.busy:
                    studio.pause_requested.set()
                    studio.worker.join()
