import numpy as np
import pytest
import torch

from playagents.cli import score
from playagents.game import Catch
from playagents.ppo import Policy, gae, train


def test_optimal():
    assert score(lambda obs: np.sign(obs[:, 1]).astype(int) + 1)["caught"] == 81


def test_stationary():
    assert score(lambda obs: np.ones(len(obs), dtype=int))["caught"] == 9


def test_lanes():
    g = Catch(2)
    g.target = np.array([0, 4])
    g.player = np.array([0, 8])
    old = g.observe()
    for t in range(g.horizon):
        x, r, d = g.step(np.array([0, 2], dtype=np.uint8))
        assert x.dtype == np.float32
        if t < 7:
            np.testing.assert_array_equal(g.player, [0, 8])
            assert not d.any() and not r.any()
        else:
            assert d.all() and (x[:, 2] == 1).all()
            np.testing.assert_array_equal(r, [1, -1])
    assert (old[:, 2] == 1).all()


@pytest.mark.parametrize("actions", [[1], [1.0, 2.0], [-1, 1], [1, 3]])
def test_invalid(actions):
    with pytest.raises(ValueError):
        Catch(2).step(np.array(actions))


def test_bootstrap_and_reset():
    rewards = torch.ones(2, 2)
    terminal = torch.tensor([[True, False], [False, True]])
    adv = gae(
        rewards, terminal, torch.zeros_like(rewards), torch.tensor([3.0, 4.0]), 1.0, 1.0
    )
    torch.testing.assert_close(adv, torch.tensor([[1.0, 2.0], [4.0, 1.0]]))


def test_learning_and_reload(tmp_path):
    torch.set_num_threads(1)
    game = Catch(128)
    model = train(game)
    result = score(model.act)
    assert result["caught"] >= 72
    file = tmp_path / "model.pt"
    torch.save(model.state_dict(), file)
    restored = Policy(game.features, game.actions)
    restored.load_state_dict(torch.load(file, weights_only=True))
    assert score(restored.act) == result
