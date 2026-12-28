"""Strict adapter for one agent in the Unity ML-Agents Basic scene."""

import numpy as np


class Basic:
    size, features, actions = 1, 20, 3

    def __init__(self, env, action_tuple, *, exchange_clock=None):
        self.env = env
        self.action_tuple = action_tuple
        self.name = None
        self.episodes = 0
        self.exchange_clock = exchange_clock
        self.exchanges = {}

    def _advance(self, *, respawn=False):
        """Attribute the upstream cumulative exchange timer to one Unity step."""
        clock = self.exchange_clock
        if clock is not None:
            start = clock()
        self.env.step()
        decision, terminal = self.env.get_steps(self.name)
        if clock is not None:
            elapsed = clock() - start
            kind = "respawn" if respawn else "terminal" if len(terminal) else "ongoing"
            totals = self.exchanges[kind]
            totals["calls"] += 1
            totals["seconds"] += elapsed
        return decision, terminal

    def _decision(self, steps):
        if len(steps) != 1 or steps.obs[0].shape != (1, 20):
            raise ValueError("expected one Basic decision")
        if steps.action_mask is not None and any(
            np.any(mask) for mask in steps.action_mask
        ):
            raise ValueError("masked actions are unsupported")
        self.agent = int(steps.agent_id[0])
        return steps.obs[0].astype(np.float32, copy=True)

    def reset(self):
        self.exchanges = {
            key: {"calls": 0, "seconds": 0.0}
            for key in ("ongoing", "terminal", "respawn")
        }
        self.env.reset()
        names = list(self.env.behavior_specs)
        if len(names) != 1 or names[0].split("?")[0] != "Basic":
            raise ValueError("expected the Basic scene with one behavior")
        self.name = names[0]
        spec = self.env.behavior_specs[self.name]
        if (
            [o.shape for o in spec.observation_specs] != [(20,)]
            or spec.action_spec.continuous_size
            or tuple(spec.action_spec.discrete_branches) != (3,)
        ):
            raise ValueError("unexpected Basic observation or action spec")
        decision, terminal = self.env.get_steps(self.name)
        if len(terminal):
            raise ValueError("unexpected terminal on reset")
        return self._decision(decision)

    def step(self, actions):
        if self.name is None:
            raise RuntimeError("reset before stepping")
        if (
            actions.shape != (1,)
            or actions.dtype.kind not in "iu"
            or not 0 <= actions[0] < 3
        ):
            raise ValueError("expected one integer action in [0, 2]")
        self.env.set_actions(
            self.name,
            self.action_tuple(discrete=actions.astype(np.int32).reshape(1, 1)),
        )
        decision, terminal = self._advance()
        done = bool(len(terminal))
        source = terminal if done else decision
        if len(source) != 1 or int(source.agent_id[0]) != self.agent:
            raise ValueError("Basic agent changed without an episode boundary")
        reward = source.reward.astype(np.float32, copy=True)
        if done:
            if terminal.interrupted[0]:
                raise ValueError("time-limit bootstrapping unsupported")
            self.episodes += 1
            if not len(decision):
                decision, extra = self._advance(respawn=True)
                if len(extra):
                    raise ValueError("expected a fresh decision after terminal")
        return self._decision(decision), reward, np.array([done])
