"""The batched game interface and a CPU reference implementation."""

from typing import Protocol

import numpy as np


class Game(Protocol):
    size: int
    features: int
    actions: int

    def reset(self) -> np.ndarray: ...
    def step(self, actions: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return fresh observations, rewards and terminal flags. Auto-reset completed lanes."""
        ...


class Catch:
    """Move one cell left, stay or move right to catch a falling spark."""

    features, actions = 3, 3
    width, horizon = 9, 8

    def __init__(self, size: int, seed: int = 0):
        if size < 1:
            raise ValueError("size must be positive")
        self.size = size
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self):
        self.tick = 0
        self.player, self.target = self.rng.integers(self.width, size=(2, self.size))
        return self.observe()

    def observe(self):
        obs = np.empty((self.size, self.features), dtype=np.float32)
        obs[:, 0] = self.player / (self.width - 1)
        obs[:, 1] = (self.target - self.player) / (self.width - 1)
        obs[:, 2] = 1 - self.tick / self.horizon
        return obs

    def step(self, actions):
        if (
            actions.shape != (self.size,)
            or actions.dtype.kind not in "iu"
            or actions.min() < 0
            or actions.max() >= self.actions
        ):
            raise ValueError("expected one integer in [0, 2] per lane")
        self.player += actions.astype(np.int64, copy=False) - 1
        self.player.clip(0, self.width - 1, out=self.player)
        self.tick += 1
        done = np.full(self.size, self.tick == self.horizon)
        if self.tick == self.horizon:
            rewards = np.where(self.player == self.target, 1.0, -1.0).astype(np.float32)
            return self.reset(), rewards, done
        return self.observe(), np.zeros(self.size, dtype=np.float32), done
