import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import pytest

from playagents.studio import Studio, server, template


@pytest.mark.parametrize(
    ("algo", "file"),
    [("sac", "race.html"), ("ppo", "pursuit.html"), ("a2c", "pursuit.html")],
)
def test_saved_experiment(tmp_path, algo, file):
    studio = Studio(tmp_path)
    key = studio.start(algo=algo, updates=2, envs=32)
    deadline = time.monotonic() + 30
    while studio.busy and time.monotonic() < deadline:
        time.sleep(0.02)
    row = studio.runs[key]
    assert row["status"] == "complete"
    assert row["curve"][0][0] == 2048
    assert (tmp_path / key / "actor.pt").is_file()
    assert "__RUN__" not in (tmp_path / key / file).read_text(encoding="utf8")
    assert len(row["replays"]) == 3
    assert Studio(tmp_path).runs[key] == row


def test_loopback(tmp_path):
    studio = Studio(tmp_path)
    with server(studio, 0) as http:
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{http.server_port}"
            with urlopen(url + "/runs", timeout=5) as r:
                assert json.load(r)[0]["id"] == "sample"
            for request in (
                Request(url + "/train", data=b"{}"),
                Request(url + "/", headers={"Host": "external.invalid"}),
            ):
                with pytest.raises(HTTPError) as exc:
                    urlopen(request, timeout=5)
                assert exc.value.code == 403
        finally:
            http.shutdown()
            thread.join()
    assert not studio.busy
    assert "</script><bad>" not in template({"id": "</script><bad>"})
    for opts in ({"updates": 0}, {"envs": 513}, {"algo": "invalid"}, {"seed": True}):
        with pytest.raises(ValueError):
            studio.start(**opts)
