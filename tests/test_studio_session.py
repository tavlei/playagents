import json
import threading
import webbrowser

import pytest

from playagents.studio import Studio, serve, server
from playagents.studio_session import session


def test_reopen_one_folder_and_recover_stale_location(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(webbrowser, "open", seen.append)
    folder = tmp_path / "my runs"
    folder.mkdir()
    record = folder / ".studio.json"
    record.write_text("stale", encoding="utf8")
    with session(folder, False) as announce, server(Studio(folder), 0) as http:
        started = threading.Thread(target=http.serve_forever)
        started.start()
        try:
            announce(http)
            data = json.loads(record.read_text(encoding="utf8"))
            assert data["port"] == http.server_port
            serve(folder, 0, open_browser=True)
            assert seen == [f"http://127.0.0.1:{http.server_port}/"]
            with pytest.raises(RuntimeError, match="already running"):
                serve(folder, 0)
            record.write_text(json.dumps({**data, "instance": "different"}))
            with pytest.raises(RuntimeError, match="busy"):
                serve(folder, 0, open_browser=True)
            assert len(seen) == 1
        finally:
            http.shutdown()
            started.join()
    assert not record.exists()
    with session(folder, False) as announce:
        assert callable(announce)


@pytest.mark.parametrize("port", [-1, 65536])
def test_reject_invalid_port(tmp_path, port):
    with pytest.raises(ValueError, match="port"):
        serve(tmp_path, port)
