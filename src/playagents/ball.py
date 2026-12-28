"""Adapter for synchronized platforms in the official 3DBall player."""

import numpy as np


class Ball:
    features, actions, continuous = 8, 2, True

    def __init__(self, env, action_tuple):
        self.env = env
        self.action_tuple = action_tuple
        self.reset()

    def reset(self):
        self.env.reset()
        names = list(self.env.behavior_specs)
        if len(names) != 1 or names[0].split("?")[0] != "3DBall":
            raise ValueError("expected only 3DBall")
        self.name = names[0]
        spec = self.env.behavior_specs[self.name]
        if (
            [o.shape for o in spec.observation_specs] != [(8,)]
            or spec.action_spec.continuous_size != 2
            or len(spec.action_spec.discrete_branches)
        ):
            raise ValueError("expected 8 vector inputs and 2 continuous actions")
        d, t = self.env.get_steps(self.name)
        if len(t) or not len(d) or len(set(d.agent_id)) != len(d):
            raise ValueError("invalid initial decision batch")
        if hasattr(self, "size") and len(d) != self.size:
            raise ValueError("agent count changed on reset")
        self.size = len(d)
        self.ids = {int(k): i for i, k in enumerate(d.agent_id)}
        self.order = np.arange(self.size)
        return d.obs[0].astype(np.float32, copy=True)

    def step(self, actions):
        if (
            actions.shape != (self.size, 2)
            or not np.isfinite(actions).all()
            or np.abs(actions).max() > 1
        ):
            raise ValueError("expected two bounded actions per platform")
        self.env.set_actions(
            self.name,
            self.action_tuple(continuous=actions[self.order].astype(np.float32)),
        )
        done = np.zeros(self.size, bool)
        reward = np.zeros(self.size, np.float32)
        self.truncated = np.zeros(self.size, bool)
        self.final_obs = np.zeros((self.size, 8), np.float32)
        for _ in range(self.size + 1):
            self.env.step()
            d, t = self.env.get_steps(self.name)
            for j, key in enumerate(t.agent_id):
                i = self.ids[int(key)]
                if done[i]:
                    raise ValueError("duplicate terminal")
                done[i] = True
                reward[i] = t.reward[j]
                self.truncated[i] = t.interrupted[j]
                self.final_obs[i] = t.obs[0][j]
            if len(d):
                if len(d) != self.size or set(d.agent_id) != self.ids.keys():
                    raise ValueError("expected synchronous, stable platform IDs")
                self.order = np.array([self.ids[int(k)] for k in d.agent_id])
                inverse = np.argsort(self.order)
                reward[~done] = d.reward[inverse][~done]
                return d.obs[0][inverse].astype(np.float32), reward, done
        raise RuntimeError("no new decisions after terminal batches")
