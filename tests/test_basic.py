from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import pytest

from playagents.basic import Basic


class Steps:
    def __init__(self, agent=None, reward=0, *, masked=False, interrupted=False):
        self.agent_id = [] if agent is None else [agent]
        self.reward = np.array([reward])
        self.interrupted = [interrupted]
        self.obs = [np.full((len(self), 20), agent or 0, dtype=np.float32)]
        self.action_mask = [np.array([[False, masked, False]])] if len(self) else None

    def __len__(self):
        return len(self.agent_id)


class Scene:
    behavior_specs: ClassVar = {
        "Basic?team=0": SimpleNamespace(
            observation_specs=[SimpleNamespace(shape=(20,))],
            action_spec=SimpleNamespace(continuous_size=0, discrete_branches=(3,)),
        )
    }

    def __init__(self, *frames):
        self.frames = [(Steps(5), Steps()), *frames]
        self.actions = []

    def reset(self):
        self.tick = 0

    def get_steps(self, name):
        assert name in self.behavior_specs
        return self.frames[self.tick]

    def set_actions(self, name, action):
        assert name in self.behavior_specs
        assert action.discrete.shape == (1, 1) and action.discrete.dtype == np.int32
        self.actions.append(int(action.discrete[0, 0]))

    def step(self):
        self.tick += 1


@pytest.mark.parametrize("delayed", [True, False])
def test_terminal_and_new_agent(delayed):
    frames = [(Steps() if delayed else Steps(6), Steps(5, 0.99))]
    if delayed:
        frames.append((Steps(6), Steps()))
    scene = Scene(*frames, (Steps(6, -0.01), Steps()))
    game = Basic(scene, SimpleNamespace)
    first = game.reset()
    obs, r, d = game.step(np.array([2]))
    assert scene.actions == [2] and game.episodes == 1
    assert d[0] and r[0] == pytest.approx(0.99)
    assert (obs == 6).all() and (first == 5).all()
    _, r, d = game.step(np.array([1]))
    assert not d[0] and r[0] == pytest.approx(-0.01)


@pytest.mark.parametrize(
    "frame,match",
    [
        ((Steps(5, masked=True), Steps()), "masked"),
        ((Steps(7), Steps()), "changed"),
        ((Steps(), Steps(5, interrupted=True)), "bootstrapping"),
    ],
)
def test_unsupported_transition(frame, match):
    game = Basic(Scene(frame), SimpleNamespace)
    game.reset()
    with pytest.raises(ValueError, match=match):
        game.step(np.array([0]))


def test_bad_action_never_sent():
    scene = Scene()
    game = Basic(scene, SimpleNamespace)
    game.reset()
    for a in ([3], [-1], [0.5], [1, 2]):
        with pytest.raises(ValueError):
            game.step(np.array(a))
    assert not scene.actions
