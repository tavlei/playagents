"""Two agents escort one beacon. Adjacent observation rows form a team."""

import numpy as np

from .pursuit import Pursuit


class Formation:
    features, actions, horizon = 9, 9, 32
    radius = 0.105

    def __init__(self, teams=64, seed=0):
        if teams < 1:
            raise ValueError("expected at least one team")
        self.teams = teams
        self.size = teams * 2
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.tick = 0
        self.players = self.rng.random((self.teams, 2, 2), dtype=np.float32)
        self.center = self.rng.uniform(0.2, 0.8, (self.teams, 2)).astype(np.float32)
        angle = self.rng.uniform(0, 2 * np.pi, self.teams)
        self.velocity = (0.03 * np.column_stack((np.cos(angle), np.sin(angle)))).astype(
            np.float32
        )
        self.phi = self.rng.uniform(0, 2 * np.pi, self.teams)
        self.slots = self._slots()
        return self.observe()

    def _slots(self):
        offset = 0.175 * np.column_stack((np.cos(self.phi), np.sin(self.phi)))
        return np.stack([self.center - offset, self.center + offset], axis=1).astype(
            np.float32
        )

    def observe(self):
        error = self.slots - self.players
        obs = np.empty((self.teams, 2, self.features), np.float32)
        obs[:, :, :2] = self.players - 0.5
        obs[:, :, 2:4] = error
        obs[:, :, 4:6] = self.velocity[:, None, :] / 0.08
        obs[:, :, 6:8] = error[:, ::-1, :]
        obs[:, :, 8] = 1 - self.tick / self.horizon
        return obs.reshape(self.size, self.features)

    def step(self, actions):
        if (
            actions.shape != (self.size,)
            or actions.dtype.kind not in "iu"
            or actions.min() < 0
            or actions.max() >= self.actions
        ):
            raise ValueError("expected an integer action in [0, 8] per agent")
        self.players += Pursuit.moves[actions].reshape(self.teams, 2, 2)
        self.players.clip(0, 1, out=self.players)
        self.center += self.velocity
        hit = (self.center < 0.2) | (self.center > 0.8)
        self.velocity[hit] *= -1
        self.center[:] = np.where(
            self.center > 0.8,
            1.6 - self.center,
            np.where(self.center < 0.2, 0.4 - self.center, self.center),
        )
        self.phi += 0.10
        self.slots[:] = self._slots()
        distance = np.linalg.norm(self.players - self.slots, axis=2)
        inside = distance <= self.radius
        self.in_formation = inside.all(axis=1)
        reward = inside.astype(np.float32) - distance + self.in_formation[:, None]
        self.tick += 1
        done = self.tick == self.horizon
        return (
            (self.reset() if done else self.observe()),
            reward.flatten(),
            np.full(self.size, done),
        )


def evaluate(policy, teams=512):
    """Run matched pairs with zero, one or two trained agents."""
    rates = {}
    for name in ("random", "mixed", "trained"):
        game = Formation(teams, seed=9031)
        rng = np.random.default_rng(71)
        obs = game.observe()
        hits = 0
        for _ in range(game.horizon):
            actions = rng.integers(9, size=game.size)
            if name != "random":
                stride = 2 if name == "mixed" else 1
                actions[::stride] = policy(obs[::stride])
            obs, _, _ = game.step(actions)
            hits += game.in_formation.sum()
        rates[name] = float(hits / (teams * game.horizon))
    return rates
