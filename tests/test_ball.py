from types import SimpleNamespace as NS

import numpy as np
import pytest

from playagents.ball import Ball


def batch(ids):
    return NS(
        agent_id=np.array(ids),
        obs=[np.repeat(np.array(ids)[:, None], 8, axis=1)],
        reward=np.ones(len(ids)),
        interrupted=np.zeros(len(ids), bool),
    )


class Steps:
    def __init__(self, ids):
        self.__dict__.update(vars(batch(ids)))

    def __len__(self):
        return len(self.agent_id)


class Player:
    def __init__(self, frames):
        self.frames = frames
        self.behavior_specs = {
            "3DBall?team=0": NS(
                observation_specs=[NS(shape=(8,))],
                action_spec=NS(continuous_size=2, discrete_branches=()),
            )
        }

    def reset(self):
        self.i = 0

    def get_steps(self, name):
        return self.frames[self.i]

    def step(self):
        self.i += 1

    def set_actions(self, name, act):
        self.last = act.continuous


def test_delayed_and_reordered_platforms():
    t = Steps([3])
    t.reward[0] = -1
    player = Player(
        [
            (Steps([3, 8]), Steps([])),
            (Steps([]), t),
            (Steps([8, 3]), Steps([])),
            (Steps([3, 8]), Steps([])),
        ]
    )
    game = Ball(player, NS)
    obs, r, d = game.step(np.zeros((2, 2)))
    np.testing.assert_array_equal(obs[:, 0], [3, 8])
    np.testing.assert_array_equal(r, [-1, 1])
    np.testing.assert_array_equal(d, [True, False])
    game.step(np.eye(2))
    np.testing.assert_array_equal(player.last, np.eye(2)[::-1])


def test_timeout_and_bad_actions():
    t = Steps([8])
    t.interrupted[0] = True
    player = Player([(Steps([3, 8]), Steps([])), (Steps([3, 8]), t)])
    game = Ball(player, NS)
    with pytest.raises(ValueError):
        game.step(np.full((2, 2), np.nan))
    game.step(np.eye(2))
    assert game.truncated.tolist() == [False, True]
    assert game.final_obs[1, 0] == 8
