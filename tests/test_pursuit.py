import numpy as np
import pytest
import torch

from playagents.cli import experiment, load_model
from playagents.pursuit import Pursuit, evaluate


def test_pursuit_bounces_and_clips():
    g = Pursuit(2)
    g.player[:] = [[0, 0], [1, 1]]
    g.target[:] = [[0.01, 0.99], [0.99, 0.01]]
    g.velocity[:] = [[-0.04, 0.04], [0.04, -0.04]]
    obs, reward, done = g.step(np.array([0, 8]))
    np.testing.assert_allclose(g.player, [[0, 0], [1, 1]])
    np.testing.assert_allclose(g.target, [[0.03, 0.97], [0.97, 0.03]], atol=1e-6)
    np.testing.assert_allclose(g.velocity, [[0.04, -0.04], [-0.04, 0.04]])
    assert reward.dtype == obs.dtype == np.float32 and not done.any()


def test_last_step_uses_terminal_distance():
    g = Pursuit(2)
    g.tick = g.horizon - 1
    g.player[:] = [[0, 0], [1, 0]]
    g.target[:] = [[0, 0], [0, 0]]
    g.velocity[:] = 0
    obs, r, d = g.step(np.array([4, 4]))
    assert d.all() and (obs[:, 6] == 1).all()
    np.testing.assert_array_equal(r, [1, -1])
    np.testing.assert_array_equal(g.locked, [True, False])


def test_seed_and_ownership():
    a, b = Pursuit(10, 7), Pursuit(10, 7)
    first = a.observe()
    saved = first.copy()
    for _ in range(65):
        for x, y in zip(a.step(np.arange(10) % 9), b.step(np.arange(10) % 9)):
            np.testing.assert_array_equal(x, y)
    np.testing.assert_equal(first, saved)
    with pytest.raises(ValueError):
        a.step(np.full(10, 9))


@pytest.mark.parametrize("algo", ["ppo", "a2c"])
def test_pursuit_training(algo, tmp_path):
    agent, metrics = experiment("pursuit", algo, 128, 0, 40)
    assert metrics["tracking_rate"] > 0.6
    assert metrics["transitions"] == 163840
    assert sum(metrics["loop_pct"].values()) == pytest.approx(100, abs=0.03)
    path = tmp_path / "policy.pt"
    torch.save(agent.state_dict(), path)
    assert (
        evaluate(load_model(path, "pursuit").act)["tracking_rate"]
        == metrics["tracking_rate"]
    )
    with pytest.raises(ValueError, match="game"):
        load_model(path, "catch")
