from types import SimpleNamespace

import numpy as np
import pytest
import torch

import playagents as pa
from playagents.ppo import Policy, bootstrap_timeouts


class Switches:
    """The single valid move changes every tick and the mask is reused."""

    features, actions, size = 2, 3, 4

    def reset(self):
        self.i = 0
        self.action_mask = np.ones((4, 3), bool)
        self.action_mask[:, 0] = False
        return np.zeros((4, 2), np.float32)

    def step(self, actions):
        assert (actions == self.i % 3).all()
        self.i += 1
        self.action_mask[:] = True
        self.action_mask[:, self.i % 3] = False
        return (
            np.zeros((4, 2), np.float32),
            np.ones(4, np.float32),
            np.full(4, self.i % 4 == 0),
        )


@pytest.mark.parametrize("algo", ["ppo", "a2c"])
def test_masked_sampling_and_custom_model(tmp_path, algo):
    game = Switches()
    assert pa.check_game(game, steps=12)["episodes"] == 12
    model = pa.train(game, algo, updates=2)
    assert all(torch.isfinite(p).all() for p in model.parameters())
    file = tmp_path / "game.pt"
    pa.save(model, file)
    loaded = pa.load(file, game)
    report = pa.evaluate(loaded, game, episodes_per_lane=3, max_steps=15)
    assert report["episodes"] == 12 and report["mean_return"] == 4
    with pytest.raises(ValueError, match="episodes"):
        pa.evaluate(loaded, game, episodes_per_lane=1, max_steps=2)


def test_mask_failures():
    model = Policy(2, 3)
    x = np.zeros((4, 2), np.float32)
    for mask in (
        np.ones((4, 3), bool),
        np.zeros((4, 1), bool),
        np.zeros((4, 3), np.int32),
    ):
        with pytest.raises(ValueError, match="mask"):
            model.act(x, action_mask=mask)


def test_timeout_not_terminal_bootstrap():
    game = SimpleNamespace(
        size=3,
        features=2,
        truncated=np.array([True, False, False]),
        final_obs=np.array([[2, 7], [100, 101], [3, 5]], np.float32),
    )
    r = torch.ones(3)

    def value(x):
        return None, x[:, 0]

    torch.testing.assert_close(
        bootstrap_timeouts(game, value, r, np.array([True, True, False]), 0.5),
        torch.tensor([2.0, 1.0, 1.0]),
    )
    torch.testing.assert_close(r, torch.ones(3))
    with pytest.raises(ValueError, match="truncated"):
        bootstrap_timeouts(game, value, r, np.array([False, True, False]), 0.5)


def test_validator_rejects_mutated_buffers():
    class Bad(Switches):
        def reset(self):
            self.x = super().reset()
            return self.x

        def step(self, a):
            self.x += 1
            return self.x, np.zeros(4, np.float32), np.zeros(4, bool)

    with pytest.raises(ValueError, match="mutated"):
        pa.check_game(Bad())


def test_validator_rejects_bad_rewards():
    class Bad(Switches):
        def step(self, a):
            return (
                np.zeros((4, 2), np.float32),
                np.full(4, np.nan, np.float32),
                np.zeros(4, bool),
            )

    with pytest.raises(ValueError, match="reward"):
        pa.check_game(Bad())


def test_malformed_actor_files(tmp_path):
    path = tmp_path / "actor.pt"
    params = Policy(2, 3).state_dict()
    params["net.0.bias"][0] = float("nan")
    for invalid in [
        params,
        {},
        [],
        {"value.0.weight": "broken"},
        Policy(2, 4).state_dict(),
    ]:
        torch.save(invalid, path)
        with pytest.raises(ValueError):
            pa.load(path, Switches())


def test_selector_detaches_winner_keeps_first_tie_and_scores_last():
    selector = pa.PolicySelector(Switches(), every=2)
    model = Policy(2, 3)
    selector(32, model)
    assert not selector.history
    selector(64, model)
    saved = model.net[0].weight.detach().clone()
    with torch.no_grad():
        model.net[0].weight.add_(2)
    best = selector.finish(96, model)
    assert selector.best["tick"] == 64
    assert [r["tick"] for r in selector.history] == [64, 96]
    assert selector.finish(96, model) is best and not best.training
    assert len(selector.history) == 2
    torch.testing.assert_close(saved, best.net[0].weight)


def test_selector_callback_has_no_impact_on_training():
    expected = pa.train(pa.make("catch", 16, 1), updates=3)
    choose = pa.PolicySelector(pa.make("catch", 16, 2), every=1)
    actual = pa.train(pa.make("catch", 16, 1), updates=3, callback=choose)
    for a, b in zip(expected.parameters(), actual.parameters()):
        assert torch.equal(a, b)
