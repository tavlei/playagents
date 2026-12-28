"""Synchronous vector observations over the ML-Agents player protocol."""

from collections import defaultdict, deque
from contextlib import contextmanager
from itertools import product
from math import prod

import numpy as np

from .unity_transport import Player, command
from .validation import check_mask


@contextmanager
def from_unity(
    player, *, scene=None, seed=0, time_scale=20, timeout=30, log=None, shared=False
):
    """Launch one trusted player. Pass a full scene asset path for a scene selector."""
    with Player(
        player, scene=scene, seed=seed, time_scale=time_scale, timeout=timeout, log=log
    ) as transport:
        yield UnityGame(transport, shared=shared)


def _schema(brain):
    spec = brain.action_spec
    branches = tuple(spec.discrete_branch_sizes)
    continuous = spec.num_continuous_actions
    if bool(continuous) == bool(branches) or continuous < 0:
        raise ValueError("expected either continuous or discrete controls per behavior")
    if spec.num_discrete_actions != len(branches) or any(n < 1 for n in branches):
        raise ValueError("invalid discrete action branches")
    if prod(branches) > 4096 or len(branches) > 32:
        raise ValueError(
            "too many joint actions. Use up to 32 branches and 4096 combinations."
        )
    return continuous, branches


def _sensors(agent):
    shapes = [tuple(item.shape) for item in agent.observations]
    if not shapes or any(len(shape) != 1 or shape[0] < 1 for shape in shapes):
        raise ValueError(f"expected fixed vector sensors, received {shapes}")
    return tuple(shape[0] for shape in shapes)


class UnityGame:
    """One lane per agent, with stable lane order across decisions and resets."""

    def __init__(self, player, *, shared=False):
        self.player = player
        self.shared = shared
        self.specs = {}
        self.ready = False
        self._learn(player.initial)
        self._learn(player.handshake.rl_initialization_output)
        self.reset()

    def _learn(self, init):
        for brain in init.brain_parameters:
            name = brain.brain_name
            schema = _schema(brain)
            if name in self.specs and self.specs[name] != schema:
                raise ValueError("Unity action schema changed during a run")
            self.specs[name] = schema
        if len(self.specs) > 1 and not self.shared:
            raise ValueError(
                "multiple Unity behaviors. Use shared=True only for identical tasks"
            )
        if len(set(self.specs.values())) > 1:
            raise ValueError("shared policies require identical action spaces")
        if hasattr(self, "names") and self.specs.keys() != set(self.names):
            raise ValueError("Unity behavior set changed during a run")

    def _rows(self, frame):
        self._learn(frame.rl_initialization_output)
        for name in sorted(frame.rl_output.agentInfos):
            if name not in self.specs:
                raise ValueError("unknown Unity behavior")
            for agent in frame.rl_output.agentInfos[name].value:
                if agent.group_id or agent.group_reward:
                    raise ValueError(
                        "group reward and group assignment require a team trainer"
                    )
                if not np.isfinite(agent.reward):
                    raise ValueError("Unity returned a non-finite reward")
                yield (name, agent.id), agent

    def reset(self):
        self.ready = False
        # Reset can also flush terminals for the discarded episode, including
        # agents that changed behavior. Only new decisions belong to this batch.
        rows = [(key, a) for key, a in self._rows(self.player.reset()) if not a.done]
        if not rows:
            raise ValueError("Unity reset must return decisions for all agents")
        sensors = _sensors(rows[0][1])
        if hasattr(self, "size") and (
            len(rows) != self.size or sensors != self.sensors
        ):
            raise ValueError("Unity agent count or sensor shapes changed on reset")
        self.names = sorted(self.specs)
        self.size = len(rows)
        self.sensors = sensors
        self.features = sum(sensors)
        controls, self.branches = self.specs[self.names[0]]
        self.continuous = controls > 0
        self.actions = controls or prod(self.branches)
        if self.branches:
            self.choices = np.asarray(
                list(product(*(range(n) for n in self.branches))), np.int32
            )
        self.lanes = {key: i for i, (key, _) in enumerate(rows)}
        if len(self.lanes) != self.size:
            raise ValueError("duplicate Unity agent ID on reset")
        self.truncated = np.zeros(self.size, bool)
        self.final_obs = np.zeros((self.size, self.features), np.float32)
        return self._observe(rows)

    def _read(self, agent, row):
        if len(agent.observations) != len(self.sensors):
            raise ValueError("Unity sensor count changed")
        offset = 0
        for sensor, width in zip(agent.observations, self.sensors):
            if (
                list(sensor.shape) != [width]
                or sensor.compression_type
                or len(sensor.float_data.data) != width
            ):
                raise ValueError(
                    "expected uncompressed, fixed-length float observations"
                )
            row[offset : offset + width] = sensor.float_data.data
            offset += width

    def _observe(self, rows):
        self.order = defaultdict(list)
        obs = np.empty((self.size, self.features), np.float32)
        blocked = None
        for key, agent in rows:
            lane = self.lanes[key]
            self.order[key[0]].append(lane)
            self._read(agent, obs[lane])
            if agent.action_mask:
                if len(agent.action_mask) != sum(self.branches):
                    raise ValueError(
                        "Unity mask length must match the sum of branch sizes"
                    )
                mask = np.asarray(agent.action_mask, bool)
                if blocked is None:
                    blocked = np.zeros((self.size, self.actions), bool)
                start = 0
                for j, width in enumerate(self.branches):
                    blocked[lane] |= mask[start + self.choices[:, j]]
                    start += width
        if not np.isfinite(obs).all():
            raise ValueError("Unity returned non-finite observations")
        self.action_mask = check_mask(blocked, self.size, self.actions)
        self.ready = True
        return obs

    def controls(self, actions):
        """Convert flat joint action IDs into one integer per discrete branch."""
        x = np.asarray(actions)
        if self.continuous:
            if (
                x.shape != (self.size, self.actions)
                or x.dtype.kind not in "fiu"
                or not np.isfinite(x).all()
                or (x < -1).any()
                or (x > 1).any()
            ):
                raise ValueError("expected finite Unity controls in [-1, 1]")
            return x.astype(np.float32, copy=False)
        if (
            x.shape != (self.size,)
            or x.dtype.kind not in "iu"
            or x.min() < 0
            or x.max() >= self.actions
        ):
            raise ValueError("invalid discrete Unity actions")
        if (
            self.action_mask is not None
            and self.action_mask[np.arange(self.size), x].any()
        ):
            raise ValueError("attempted a blocked Unity action")
        return self.choices[x]

    def _match(self, decisions, done):
        # IDs can survive an episode or be replaced. Only vacant terminal lanes
        # may take a new ID. Preserve the order used by Unity for the next reply.
        present = {key for key, _ in decisions}
        if len(present) != self.size or len(decisions) != self.size:
            raise ValueError(
                "expected a full synchronous batch of unique Unity decisions"
            )
        free = deque()
        for key in list(self.lanes):
            if key not in present:
                lane = self.lanes.pop(key)
                if not done[lane]:
                    raise ValueError("Unity agent disappeared without a terminal")
                free.append(lane)
        for key, _ in decisions:
            if key not in self.lanes:
                if not free:
                    raise ValueError("unexpected Unity agent")
                self.lanes[key] = free.popleft()

    def step(self, actions):
        if not self.ready:
            raise RuntimeError("reset the Unity game before stepping")
        batch = self.controls(actions)
        message = command()
        for name, lanes in self.order.items():
            values = message.unity_input.rl_input.agent_actions[name].value
            for lane in lanes:
                action = values.add()
                target = (
                    action.continuous_actions
                    if self.continuous
                    else action.discrete_actions
                )
                target.extend(batch[lane].tolist())
        self.ready = False
        reward = np.zeros(self.size, np.float32)
        done = np.zeros(self.size, bool)
        self.truncated.fill(False)
        for _ in range(self.size + 1):
            decisions = []
            frame = self.player.exchange(message)
            for key, agent in self._rows(frame):
                if not agent.done:
                    decisions.append((key, agent))
                    continue
                if key not in self.lanes or done[self.lanes[key]]:
                    raise ValueError("unknown or duplicate terminal agent")
                lane = self.lanes[key]
                done[lane] = True
                reward[lane] = agent.reward
                self.truncated[lane] = agent.max_step_reached
                if self.truncated[lane]:
                    self._read(agent, self.final_obs[lane])
                    if not np.isfinite(self.final_obs[lane]).all():
                        raise ValueError("non-finite terminal observations")
            if decisions:
                self._match(decisions, done)
                for key, agent in decisions:
                    lane = self.lanes[key]
                    if not done[lane]:
                        reward[lane] = agent.reward
                return self._observe(decisions), reward, done
            # A terminal-only message needs an empty STEP before the next decision.
            message = command()
            message.unity_input.rl_input.command = 0
        raise RuntimeError("no Unity decisions after terminal exchanges")
