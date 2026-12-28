import json
import sys

import pytest

from playagents.cli import main


def test_cli_racing(monkeypatch, tmp_path, capsys):
    def run(*args):
        monkeypatch.setattr(sys, "argv", ["playagents", *args])
        main()
        return json.loads(capsys.readouterr().out)

    path = str(tmp_path / "driver.pt")
    result = run(
        "train", "--game", "racing", "--updates", "2", "--envs", "32", "--save", path
    )
    assert result["algo"] == "sac" and result["transitions"] == 2048
    assert result["mean_laps"] == run("eval", path, "--game", "racing")["mean_laps"]
    with pytest.raises(SystemExit) as error:
        run("train", "--game", "racing", "--algo", "ppo")
    assert error.value.code == 2
