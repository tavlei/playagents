import numpy as np
import pytest
import torch

from playagents.formation import Formation, evaluate
from playagents.ppo import train


def test_shared_bonus_and_terminal_observations():
    game = Formation(2)
    game.center[:] = 0.5
    game.velocity[:] = 0
    game.phi[:] = -0.1
    game.tick = 31
    game.players[:] = [[0.325, 0.5], [0.675, 0.5]]
    game.players[1, 1] = [0.875, 0.5]
    obs, rewards, terminal = game.step(np.full(4, 4))
    np.testing.assert_allclose(rewards, [2, 2, 1, -0.2], atol=1e-6)
    np.testing.assert_array_equal(game.in_formation, [True, False])
    assert terminal.all() and (obs[:, -1] == 1).all()
    assert obs.dtype == rewards.dtype == np.float32


def test_paired_observations_and_resets():
    a, b = Formation(5, 17), Formation(5, 17)
    first = a.observe()
    frozen = first.copy()
    for _ in range(70):
        obs, r, d = a.step(np.arange(10) % 9)
        for actual, expected in zip((obs, r, d), b.step(np.arange(10) % 9)):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(obs[:, 6:8], obs[np.arange(10) ^ 1, 2:4])
        assert ((a.slots >= 0) & (a.slots <= 1)).all()
    np.testing.assert_array_equal(first, frozen)
    with pytest.raises(ValueError):
        a.step(np.zeros(5, int))


def test_formation_training():
    torch.set_num_threads(1)
    model = train(Formation())
    rates = evaluate(model.act)
    assert rates["trained"] > 0.65
    assert rates["mixed"] < 0.1 and rates["random"] < 0.01
