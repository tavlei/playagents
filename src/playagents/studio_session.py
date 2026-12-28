"""One Studio writer per directory and safe re-opening of an active session."""

import json
import threading
import webbrowser
from contextlib import contextmanager
from http.client import HTTPConnection, HTTPException
from pathlib import Path

from filelock import FileLock, Timeout

from .checkpoints import atomic_file


def _running_port(location):
    """Require a matching live instance before reusing a local URL."""
    try:
        data = json.loads(location.read_text(encoding="utf8"))
        port = data["port"]
        if type(port) is not int or not 0 < port <= 65535:
            return None
        connection = HTTPConnection("127.0.0.1", port, timeout=1)
        try:
            connection.request("GET", "/session")
            response = connection.getresponse()
            if (
                response.status == 200
                and json.loads(response.read(256))["instance"] == data["instance"]
            ):
                return port
        finally:
            connection.close()
    except (OSError, HTTPException, ValueError, TypeError, KeyError, RecursionError):
        pass
    return None


def _show(port, folder, open_browser):
    url = f"http://127.0.0.1:{port}/"
    print(f"Studio: {url}  Runs: {folder}", flush=True)
    if open_browser:
        threading.Thread(target=webbrowser.open, args=(url,), daemon=True).start()


@contextmanager
def session(folder, open_browser):
    """Only the lock holder can publish the location or start training."""
    target = Path(folder).resolve()
    target.mkdir(parents=True, exist_ok=True)
    location = target / ".studio.json"
    lock = FileLock(target / ".studio.lock")
    try:
        lock.acquire(timeout=0.5)
    except Timeout as exc:
        existing = _running_port(location)
        if not existing:
            raise RuntimeError(
                "This Studio folder is busy. Try again shortly or choose another --runs directory."
            ) from exc
        if not open_browser:
            raise RuntimeError(
                f"Studio is already running at http://127.0.0.1:{existing}/"
            ) from exc
        print(f"Studio is already running at http://127.0.0.1:{existing}/", flush=True)
        webbrowser.open(f"http://127.0.0.1:{existing}/")
        yield None
        return

    def announce(http):
        data = {"port": http.server_port, "instance": http.studio_instance}
        with atomic_file(location) as f:
            f.write(json.dumps(data).encode())
        _show(http.server_port, target, open_browser)

    try:
        yield announce
    finally:
        try:
            location.unlink(missing_ok=True)
        finally:
            lock.release()
