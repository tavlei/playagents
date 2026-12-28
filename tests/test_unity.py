"""Check real wire messages without a Unity installation."""

from collections import deque

import numpy as np
import pytest

from playagents.unity import UnityGame
from playagents.unity_transport import command

pytest.importorskip("grpc")
pytest.importorskip("google.protobuf")


def output():
    return command().unity_output


def agent(
    frame, key, *, name="Team", value=0, reward=0, done=False, timeout=False, mask=()
):
    row = frame.rl_output.agentInfos[name].value.add()
    row.id, row.reward = key, reward
    row.done, row.max_step_reached = done, timeout
    row.action_mask.extend(mask)
    for vector in [[value, 2], [value + 10]]:
        obs = row.observations.add()
        obs.shape.append(len(vector))
        obs.float_data.data.extend(vector)
    return row


def brain(frame, name="Team", branches=(2, 3), controls=0):
    b = frame.rl_initialization_output.brain_parameters.add()
    b.brain_name = name
    b.action_spec.num_discrete_actions = len(branches)
    b.action_spec.discrete_branch_sizes.extend(branches)
    b.action_spec.num_continuous_actions = controls


class Frames:
    def __init__(self, *frames):
        self.initial = output().rl_initialization_output
        self.handshake = output()
        self.frames = deque(frames)
        self.commands = []

    def reset(self):
        return self.frames.popleft()

    def exchange(self, msg):
        self.commands.append(msg.unity_input.rl_input)
        return self.frames.popleft()


def test_branches_masks_and_order():
    a, b, c = output(), output(), output()
    brain(a)
    agent(a, 7, mask=[False, True, False, True, False])
    agent(a, 9)
    agent(b, 9, value=3, reward=1)
    agent(b, 7, value=2, reward=2)
    agent(c, 7)
    agent(c, 9)
    player = Frames(a, b, c)
    game = UnityGame(player)
    assert (game.size, game.features, game.actions) == (2, 3, 6)
    assert game.action_mask.tolist() == [
        [False, True, False, True, True, True],
        [False] * 6,
    ]
    with pytest.raises(ValueError, match="blocked"):
        game.step(np.array([1, 3]))
    assert not player.commands
    obs, rewards, done = game.step(np.array([2, 4]))
    assert obs.tolist() == [[2, 2, 12], [3, 2, 13]]
    assert rewards.tolist() == [2, 1] and not done.any() and game.action_mask is None
    game.step(np.array([0, 5]))
    assert [
        [list(a.discrete_actions) for a in msg.agent_actions["Team"].value]
        for msg in player.commands
    ] == [[[0, 2], [1, 1]], [[1, 2], [0, 0]]]


def test_terminal_only_exchange_and_new_identity():
    a, b, c = output(), output(), output()
    brain(a, branches=(), controls=2)
    agent(a, 5)
    agent(a, 1)
    agent(b, 1, value=9, reward=-2, done=True, timeout=True)
    agent(c, 2, value=4)
    agent(c, 5, value=5, reward=1)
    player = Frames(a, b, c)
    game = UnityGame(player)
    with pytest.raises(ValueError, match="controls"):
        game.step(np.array([[0, 1], [2, 0]]))
    obs, r, d = game.step(np.full((2, 2), -0.5))
    assert r.tolist() == [1, -2] and d.tolist() == [False, True]
    assert game.truncated.tolist() == [False, True]
    assert game.final_obs[1].tolist() == [9, 2, 19]
    assert obs[:, 0].tolist() == [5, 4]
    assert list(
        player.commands[0].agent_actions["Team"].value[0].continuous_actions
    ) == [-0.5, -0.5]
    assert not player.commands[1].agent_actions


def test_shared_behaviors_require_opt_in_and_can_switch_after_terminal():
    a, b = output(), output()
    brain(a)
    brain(a, "Second")
    agent(a, 2, done=True)
    agent(a, 2)
    agent(a, 3, name="Second")
    agent(b, 2, done=True, reward=2)
    agent(b, 3, name="Second", value=1)
    agent(b, 2, name="Second", value=2)
    with pytest.raises(ValueError, match="multiple"):
        UnityGame(Frames(a))
    game = UnityGame(Frames(a, b), shared=True)
    obs, rewards, done = game.step(np.array([1, 0]))
    assert rewards.tolist() == [0, 2] and done.tolist() == [False, True]
    assert obs[:, 0].tolist() == [1, 2]


@pytest.mark.parametrize(
    "bad",
    [
        "duplicate",
        "vanished",
        "partial",
        "shape",
        "group",
        "mask",
        "hybrid",
        "visual",
        "overflow",
        "nan",
        "terminal",
    ],
)
def test_reject_unsupported_or_malformed_batches(bad):
    a, b = output(), output()
    brain(
        a,
        controls=1 if bad == "hybrid" else 0,
        branches=(100, 100) if bad == "overflow" else (2, 3),
    )
    first = agent(a, 1)
    agent(a, 2)
    row = agent(b, 3 if bad == "vanished" else 1)
    if bad != "partial":
        agent(b, 1 if bad == "duplicate" else 2)
    if bad == "shape":
        row.observations[0].shape[0] = 1
    if bad == "group":
        first.group_reward = 0.1
    if bad == "mask":
        first.action_mask.extend([True] * 5)
    if bad == "visual":
        first.observations[0].shape.append(2)
    if bad == "nan":
        row.reward = float("nan")
    if bad == "terminal":
        agent(b, 9, done=True)
    with pytest.raises(ValueError):
        UnityGame(Frames(a, b)).step(np.array([1, 2]))
