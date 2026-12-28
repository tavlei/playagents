import json
import sys

import numpy as np
import pytest
import torch

import playagents as pa
from playagents.cli import main
from playagents.drives import read_drive, teacher_examples
from playagents.racing import Racing


def demonstration():
    return {
        "format": "playagents.racing.v1",
        "initial_radius": 0.71,
        "track": [0.71] * 128,
        "actions": [[0, 1]] * 128,
    }


def test_read_drive_replays_states(tmp_path):
    path = tmp_path / "demo.json"
    path.write_text(json.dumps(demonstration()))
    states, actions, stats = read_drive(path)
    assert states.shape == (128, 7) and actions.shape == (128, 2)
    assert states.dtype == actions.dtype == np.float32
    np.testing.assert_array_equal(states[0], [0, 0, 0, 0, 0, 0, 1])
    assert states[1, 1] == np.float32(0.16)
    assert stats["laps"] > 1.9 and stats["offroad_ticks"] == 0
    for bad in [
        {"format": "wrong"},
        {"track": [1] * 127},
        {"track": [float("nan")] * 128},
        {"initial_radius": 42},
        {"actions": [[0, 1.1]] * 128},
        {"actions": None},
    ]:
        path.write_text(json.dumps({**demonstration(), **bad}))
        with pytest.raises(ValueError):
            read_drive(path)


def test_discrete_masks_and_repeatability(tmp_path):
    game = pa.make("catch", 128)
    obs = game.observe()
    actions = np.where(obs[:, 1] > 0, 2, 0)
    blocked = np.zeros((128, 3), bool)
    blocked[:, 1] = True
    results = []
    for _ in range(2):
        actor = pa.imitate(game, obs, actions, action_mask=blocked, epochs=16)
        results.append(actor.act(obs, action_mask=blocked))
    assert np.mean(results[0] == actions) > 0.90
    np.testing.assert_array_equal(*results)
    path = tmp_path / "actor.pt"
    pa.save(actor, path)
    np.testing.assert_array_equal(
        results[0], pa.load(path, game).act(obs, action_mask=blocked)
    )
    for y in [np.ones(128, dtype=int), np.full(128, 3), np.zeros(128, np.float32)]:
        with pytest.raises(ValueError):
            pa.imitate(game, obs, y, action_mask=blocked)


def test_teacher_collection_and_validation():
    from playagents.sac import Actor

    torch.manual_seed(23)
    actor = Actor(7, 2)
    x, y = teacher_examples(actor, 4, seed=3)
    assert x.shape == (512, 7) and y.shape == (512, 2)
    np.testing.assert_allclose(y, actor.act(x), atol=1e-6)
    with pytest.raises(ValueError):
        pa.imitate(Racing, x, y, epochs=0)
    with pytest.raises(ValueError):
        pa.imitate(Racing, x, y * 0 + 1.1)
    with pytest.raises(ValueError):
        pa.imitate(Racing, x[:, :3], y)
    with pytest.raises(ValueError):
        pa.imitate(Racing, x[:0], y[:0])


def test_cli_replay_and_teacher(tmp_path, monkeypatch, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["playagents", "imitate", *map(str, args)])
        main()
        return json.loads(capsys.readouterr().out)

    drive = tmp_path / "drive.json"
    drive.write_text(json.dumps(demonstration()))
    path = tmp_path / "driver.pt"
    html = tmp_path / "race.html"
    result = run(drive, "--epochs", 5, "--save", path, "--replay", html)
    assert result["loss"][-1] < result["loss"][0]
    assert result["recordings"][0]["offroad_ticks"] == 0
    assert result["metrics"] == pa.evaluate(pa.load(path, "racing"), "racing")
    assert (
        "playagents.racing.v1" in html.read_text()
        and "__DUEL__" not in html.read_text()
    )
    cloned = run("--teacher", path, "--tracks", 3, "--save", tmp_path / "other.pt")
    assert cloned["examples"] == 384 and cloned["teacher_metrics"] == result["metrics"]
    for bad in [
        (drive, "--save", drive),
        ("--teacher", path, "--save", path),
        ("--save", path),
        (drive, "--tracks", 1, "--save", path),
    ]:
        with pytest.raises(SystemExit):
            run(*bad)


def test_studio_teaches_from_best_drives(tmp_path):
    from playagents.studio_runs import Studio

    studio = Studio(tmp_path)
    actions = demonstration()["actions"]
    drives = [{"index": i, "actions": actions} for i in (0, 2)]
    for bad in (
        [],
        [drives[0], drives[0]],
        [{"index": -1, "actions": actions}],
        [{"index": 0, "actions": [[0, 1]]}],
    ):
        with pytest.raises(ValueError):
            studio.teach("sample", bad)
    assert not list(tmp_path.iterdir())
    key = studio.teach("sample", drives)
    studio.worker.join(20)
    assert not studio.busy
    row = studio.runs[key]
    assert row["status"] == "complete" and row["parent"] == "sample"
    assert row["examples"] == 256 and row["curve"][-1][0] == 4096
    assert row["algo"] == "bc" and "training.ckpt" not in row["files"]
    assert {"drive-ember.json", "drive-ridge.json", "actor.pt", "race.html"} <= set(
        row["files"]
    )
    _, recorded, stats = read_drive(studio.artifact(key, "drive-ember.json"))
    np.testing.assert_array_equal(recorded, actions)
    assert row["demonstrations"]["drive-ember.json"] == stats
    assert Studio(tmp_path).runs[key] == row
    with pytest.raises(ValueError, match="no saved"):
        studio.extend(key, 10)
