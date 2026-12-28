import json
import socket
import subprocess
import sys
from pathlib import Path

import pytest

import playagents as pa
from playagents.cli import main
from playagents.unity_transport import Player

pytest.importorskip("grpc")
pytest.importorskip("google.protobuf")


@pytest.fixture
def peer(monkeypatch):
    children = []
    start = subprocess.Popen

    def stub(command, **kwargs):
        program, *args = command
        assert program == str(Path(sys.executable).resolve())
        mode = (
            args[args.index("--mlagents-scene-name") + 1]
            if "--mlagents-scene-name" in args
            else "ok"
        )
        kwargs.pop("stderr")
        child = start(
            [
                sys.executable,
                str(Path(__file__).with_name("unity_peer.py")),
                mode,
                *args,
            ],
            **kwargs,
        )
        children.append(child)
        return child

    monkeypatch.setattr(subprocess, "Popen", stub)
    yield children
    for child in children:
        assert child.poll() == 0


def test_local_peer_lifecycle(peer):
    with pa.from_unity(sys.executable, timeout=8) as game:
        port = game.player.port
        assert len(peer) == 1
        assert pa.check_game(game, steps=16)["episodes"] == 4
        actor = pa.train(game, updates=1)
        assert pa.evaluate(actor, game)["mean_return"] == 1
    with socket.socket() as sock:
        sock.settimeout(1)
        assert sock.connect_ex(("127.0.0.1", port)) != 0
    with pytest.raises(RuntimeError, match="closed"):
        game.reset()


def test_bad_handshake_closes_process(peer):
    with (
        pytest.raises(ValueError, match="protocol"),
        Player(sys.executable, scene="bad", timeout=8),
    ):
        pytest.fail("accepted an incompatible version")
    assert len(peer) == 1


def test_cli_candidates_export_and_reload(peer, monkeypatch, tmp_path, capsys):
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")

    def run(*args):
        monkeypatch.setattr(
            sys,
            "argv",
            ["playagents", "unity", sys.executable, "--steps", "8", *map(str, args)],
        )
        main()
        return json.loads(capsys.readouterr().out)

    actor = tmp_path / "actor.pt"
    onnx = tmp_path / "actor.onnx"
    data = run("--candidates", 2, "--updates", 1, "--save", actor, "--onnx", onnx)
    assert data["training_steps"] == 64 and data["selected_seed"] == 0
    assert data["actor"]["episodes"] == 2
    assert data["onnx_checked"] == 8 and onnx.exists()
    assert data["actor"] == run("--load", actor)["actor"]
    assert run("--check-only")["check"]["transitions"] == 8
    count = len(peer)
    for args in [
        ("--onnx", actor),
        ("--save", sys.executable),
        ("--candidates", 2, "--eval-seed", 1),
        ("--load", actor, "--algo", "ppo"),
    ]:
        with pytest.raises(SystemExit) as error:
            run(*args)
        assert error.value.code == 2
    assert len(peer) == count
