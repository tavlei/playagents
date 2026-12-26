"""Pursuit: track a bouncing beacon in a unit square."""

import numpy as np


class Pursuit:
    features, actions, horizon = 7, 9, 32
    radius = 0.105
    moves = (
        np.array([(x, y) for y in (-1, 0, 1) for x in (-1, 0, 1)], np.float32) * 0.08
    )

    def __init__(self, size: int, seed: int = 0, *, speed: float = 0.035):
        if size < 1 or not 0 < speed <= 0.08:
            raise ValueError("expected positive size and speed in (0, 0.08]")
        self.size = size
        self.speed = speed
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.tick = 0
        self.player, self.target = self.rng.random((2, self.size, 2), dtype=np.float32)
        angle = self.rng.uniform(0, 2 * np.pi, self.size)
        self.velocity = (
            self.speed * np.column_stack((np.cos(angle), np.sin(angle)))
        ).astype(np.float32)
        return self.observe()

    def observe(self):
        obs = np.empty((self.size, self.features), np.float32)
        obs[:, :2] = self.player - 0.5
        obs[:, 2:4] = self.target - self.player
        obs[:, 4:6] = self.velocity / 0.08
        obs[:, 6] = 1 - self.tick / self.horizon
        return obs

    def step(self, actions):
        if (
            actions.shape != (self.size,)
            or actions.dtype.kind not in "iu"
            or actions.min() < 0
            or actions.max() >= self.actions
        ):
            raise ValueError("expected an integer action in [0, 8] per lane")
        self.player += self.moves[actions]
        self.player.clip(0, 1, out=self.player)
        self.target += self.velocity
        hit = (self.target < 0) | (self.target > 1)
        self.velocity[hit] *= -1
        self.target[:] = np.where(self.target > 1, 2 - self.target, np.abs(self.target))
        distance = np.linalg.norm(self.target - self.player, axis=1)
        self.locked = distance <= self.radius
        reward = self.locked.astype(np.float32) - distance
        self.tick += 1
        terminal = self.tick == self.horizon
        return (
            (self.reset() if terminal else self.observe()),
            reward,
            np.full(self.size, terminal),
        )


def evaluate(policy, size=512):
    """Use fixed trajectories at a higher speed than the training game."""
    game = Pursuit(size, seed=9031, speed=0.055)
    obs = game.observe()
    hits = 0
    for _ in range(game.horizon):
        obs, _, _ = game.step(policy(obs))
        hits += int(game.locked.sum())
    return {
        "tracking_rate": hits / (size * game.horizon),
        "episodes": size,
        "eval_speed": game.speed,
    }
