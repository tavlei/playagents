import numpy as np
import pytest

import playagents as pa

gym = pytest.importorskip("gymnasium")


def test_cartpole_boundaries_and_learning():
    with pa.from_gym("CartPole-v1", num_envs=8, seed=7, max_episode_steps=5) as game:
        assert game.size == 8 and game.actions == 2 and game.features == 4
        game.reset()
        for _ in range(5):
            obs, _, d = game.step(np.zeros(8, np.int64))
        assert d.all() and game.truncated.all()
        assert not np.array_equal(obs, game.final_obs)
        model = pa.train(game, updates=2)
        assert model.act(obs).shape == (8,)
    with pytest.raises(RuntimeError, match="closed"):
        game.reset()


def test_pendulum_scales_and_truncates(tmp_path):
    with pa.from_gym("Pendulum-v1", num_envs=4, seed=2, max_episode_steps=3) as game:
        game.reset()
        assert game.continuous
        np.testing.assert_array_equal(
            game.controls(np.full((4, 1), -0.75)), np.full((4, 1), -1.5)
        )
        for _ in range(3):
            _, _, d = game.step(np.full((4, 1), -0.75))
        assert d.all() and game.truncated.all()
        model = pa.train(game, updates=4)
        path = tmp_path / "actor.pt"
        pa.save(model, path)
        assert (
            pa.evaluate(pa.load(path, game), game, episodes_per_lane=2)["episodes"] == 8
        )


def test_dict_discrete_offset_and_mask():
    class Demo(gym.Env):
        observation_space = gym.spaces.Dict(
            {"a": gym.spaces.Discrete(2), "b": gym.spaces.Box(0.0, 1.0, (2,))}
        )
        action_space = gym.spaces.Discrete(3, start=5)

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            return {"a": 0, "b": np.ones(2, np.float32)}, {"action_mask": [0, 1, 0]}

        def step(self, action):
            assert action == 6
            obs, info = self.reset()
            return obs, 1.0, True, False, info

    with pa.from_gym(Demo, num_envs=4, mask_key="action_mask") as game:
        assert game.features == 4
        assert pa.check_game(game, steps=4)["episodes"] == 16


def test_action_validation_before_stepping():
    with pa.from_gym("Pendulum-v1", num_envs=2) as game:
        game.reset()
        with pytest.raises(ValueError):
            game.step(np.array([[0.5], [np.nan]]))
        assert game.envs[0].unwrapped.last_u is None


def test_singleton_factory_rejected_and_closed():
    class One(gym.Env):
        closed = False

        def close(self):
            self.closed = True

    env = One()
    with pytest.raises(ValueError, match="independent"):
        pa.from_gym(lambda: env, num_envs=2)
    assert env.closed


def test_cli_checks_training_reloads_and_invalid_inputs(tmp_path, monkeypatch, capsys):
    import json
    import sys

    from playagents.cli import main

    def run(*args):
        monkeypatch.setattr(sys, "argv", ["playagents", "gym", *map(str, args)])
        main()
        return json.loads(capsys.readouterr().out)

    actor = tmp_path / "actor.pt"
    summary = run("CartPole-v1", "--envs", 2, "--check-only")
    assert summary["check"]["transitions"] == 64 and "actor" not in summary
    result = run("CartPole-v1", "--envs", 4, "--updates", 2, "--save", actor)
    assert result["actor"]["episodes"] == 16 and result["training_steps"] == 256
    assert result["actor"] == run("CartPole-v1", "--load", actor)["actor"]
    chosen = run(
        "CartPole-v1", "--envs", 4, "--updates", 2, "--select-every", 1, "--save", actor
    )
    assert chosen["last"] == result["actor"]
    assert chosen["selected_update"] in (1, 2) and len(chosen["validation"]) == 2
    assert chosen["actor"] == run("CartPole-v1", "--load", actor)["actor"]
    for args in [
        ("CartPole-v1", "--select-every", 5, "--validation-seed", 15),
        ("CartPole-v1", "--select-every", 1, "--load", actor),
        ("PlayAgentsNonexistent-v0", "--check-only"),
        ("Pendulum-v1", "--load", actor),
        ("CartPole-v1", "--algo", "sac"),
        ("CartPole-v1", "--load", actor, "--algo", "ppo"),
    ]:
        with pytest.raises(SystemExit) as exc:
            run(*args)
        assert exc.value.code == 2
        assert "error:" in capsys.readouterr().err
