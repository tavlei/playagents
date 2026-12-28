import json
import threading
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

import numpy as np
import pytest
import torch

import playagents as pa
from playagents.studio import Studio, server


def wait(studio, key):
    deadline = time.monotonic() + 45
    while studio.busy and time.monotonic() < deadline:
        time.sleep(0.01)
    assert not studio.busy
    return studio.runs[key]


def test_checkpoint_survives_pause_restart_and_fork(tmp_path):
    studio = Studio(tmp_path)
    key = studio.start(updates=40, envs=32)
    studio.pause(key)
    record = wait(studio, key)
    assert record["status"] == "paused"
    assert 0 < record["saved_updates"] < 40
    original = (tmp_path / key / "training.ckpt").read_bytes()
    restored = Studio(tmp_path)
    child = restored.extend(key, updates=3)
    row = wait(restored, child)
    assert row["parent"] == key and row["status"] == "complete"
    assert row["updates"] == record["saved_updates"] + 3
    assert row["curve"][: len(record["curve"])] == record["curve"]
    assert row["curve"][-1][0] == row["updates"] * 32 * 32
    assert original == (tmp_path / key / "training.ckpt").read_bytes()
    reference = pa.train(pa.make("racing", 32), updates=row["updates"])
    actual = pa.load(tmp_path / child / "actor.pt", "racing")
    for x, y in zip(reference.parameters(), actual.parameters()):
        assert torch.equal(x, y)


@pytest.mark.parametrize("game", ["formation", "catch", "pursuit", "racing"])
def test_matched_replays_and_files(tmp_path, game):
    studio = Studio(tmp_path)
    algo = "sac" if game == "racing" else "ppo"
    key = studio.start(updates=3, algo=algo, game=game, envs=16)
    row = wait(studio, key)
    assert row["status"] == "complete"
    for trace in row["replays"]:
        path0, path1 = trace["paths"]
        assert len(path0) == len(path1)
        np.testing.assert_equal(path0[0], path1[0])
    assert (tmp_path / key / "training.ckpt").is_file()
    assert row["saved_updates"] == 3
    assert row["curve"][-1][0] == 1536
    restored = Studio(tmp_path)
    assert restored.runs[key] == row


def test_invalid_json_and_legacy_data(tmp_path):
    studio = Studio(tmp_path)
    key = studio.start(updates=1, game="catch", algo="ppo")
    row = wait(studio, key)
    row["status"] = "training"
    (tmp_path / key / "run.json").write_text(json.dumps(row))
    for index, data in enumerate(["{", "null", "[]", '{"status":"complete"}']):
        folder = tmp_path / str(index)
        folder.mkdir()
        (folder / "run.json").write_text(data)
    again = Studio(tmp_path)
    assert again.runs[key]["status"] == "interrupted"
    assert len(again.runs) == 2
    assert again.runs[key]["saved_updates"] == 1


def test_http_runs_and_artifacts(tmp_path):
    studio = Studio(tmp_path)
    key = studio.start(updates=1)
    wait(studio, key)
    with server(studio, 0) as http:
        thread = threading.Thread(target=http.serve_forever)
        thread.start()
        try:
            url = f"http://127.0.0.1:{http.server_port}"
            with urlopen(url + "/runs", timeout=5) as res:
                version = res.headers["ETag"]
                assert version
            with pytest.raises(HTTPError) as err:
                urlopen(
                    Request(url + "/runs", headers={"If-None-Match": version}),
                    timeout=5,
                )
            assert err.value.code == 304
            with urlopen(url + f"/files/{key}/actor.pt", timeout=5) as res:
                assert res.read() == (tmp_path / key / "actor.pt").read_bytes()
                assert "attachment" in res.headers["Content-Disposition"]
            for path in (
                "/files/sample/actor.pt",
                "/files/" + key + "/nope",
                "/files/" + key + "/../actor.pt",
            ):
                with pytest.raises(HTTPError) as err:
                    urlopen(url + path, timeout=5)
                assert err.value.code == 404
        finally:
            http.shutdown()
            thread.join()
