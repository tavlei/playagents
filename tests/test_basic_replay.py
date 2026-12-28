"""Exercise the Basic example without launching a Unity player."""

import runpy
from pathlib import Path

import numpy as np
import pytest
import torch

from playagents.ppo import Policy


class OneStepGame:
    def reset(self):
        self.actions = []
        return np.zeros((1, 20), np.float32)

    def step(self, actions):
        self.actions.append(actions.item())
        return np.zeros((1, 20), np.float32), np.array([1.0]), np.array([True])


def test_exported_actor_drives_game(tmp_path):
    pytest.importorskip("onnx")
    replay = runpy.run_path(
        str(Path(__file__).resolve().parents[1] / "examples" / "train_basic.py")
    )["replay"]
    model = Policy(20, 3)
    with torch.no_grad():
        model.net[-1].weight.zero_()
        model.net[-1].bias.copy_(torch.tensor([0.0, 1.0, 2.0, 3.0]))
    game = OneStepGame()
    result = replay(game, model, tmp_path / "basic.onnx")
    assert result["matched_actions"] == result["episodes"] == 10
    assert game.actions == [2] * 10

    # A different PyTorch reference must fail even when the scene rewards all actions.
    model.act = lambda obs: np.array([1])
    with pytest.raises(AssertionError):
        replay(game, model, tmp_path / "bad.onnx")
