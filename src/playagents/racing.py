"""Closed, procedural radial tracks. One lane per car, one track per episode."""

import numpy as np


class Racing:
    features, actions, horizon = 7, 2, 128
    continuous = True
    length = 128
    width = 0.115

    def __init__(self, size=64, seed=0, *, backend="python", track_seed=None):
        if size < 1 or backend not in ("python", "rust"):
            raise ValueError("expected positive size and python or rust backend")
        self.size = size
        self.backend = backend
        self.rng = np.random.default_rng(seed)
        self.track_seed = track_seed
        self.native = None
        if backend == "rust":
            from .native import kernel

            self.native = kernel()
        self.reset()

    def reset(self):
        rng = (
            self.rng
            if self.track_seed is None
            else np.random.default_rng(self.track_seed)
        )
        theta = np.arange(self.length) * 2 * np.pi / self.length
        self.track = np.full((self.size, self.length), 0.71)
        for freq, amp in [(2, 0.11), (3, 0.072), (5, 0.041)]:
            self.track += amp * np.cos(
                freq * theta + rng.uniform(0, 2 * np.pi, (self.size, 1))
            )
        self.state = np.zeros((self.size, 4))
        self.state[:, 1] = self.track[:, 0] + rng.uniform(-0.04, 0.04, self.size)
        self.tick = 0
        return self.observe()

    def road(self, progress):
        index = progress.astype(np.int64)
        lanes = np.arange(self.size)
        left = self.track[lanes, index % self.length]
        return left + (progress - index) * (
            self.track[lanes, (index + 1) % self.length] - left
        )

    def observe(self):
        pos, radius, speed, drift = self.state.T
        center = self.road(pos)
        return np.column_stack(
            (
                (radius - center) / self.width,
                speed / 2,
                drift / 0.05,
                *((self.road(pos + d) - center) / self.width for d in (1, 3, 6)),
                np.full(self.size, 1 - self.tick / self.horizon),
            )
        ).astype(np.float32)

    def step(self, actions):
        a = np.ascontiguousarray(actions, dtype=np.float64)
        if (
            a.shape != (self.size, 2)
            or not np.isfinite(a).all()
            or np.max(np.abs(a)) > 1
        ):
            raise ValueError("expected finite [steering, throttle] in [-1,1] per car")
        if self.native:
            self.tick += 1
            obs, reward, self.offroad = self.native(
                self.state, a, self.track, self.tick
            )
            done = self.tick == self.horizon
            return (self.reset() if done else obs), reward, np.full(self.size, done)
        else:
            pos, radius, speed, drift = self.state.T
            speed[:] = 0.84 * speed + 0.16 * (1 + a[:, 1])
            drift[:] = 0.62 * drift + 0.019 * a[:, 0]
            pos += speed
            radius[:] = np.clip(radius + drift, 0.25, 1.2)
        pos, radius, speed, _ = self.state.T
        error = np.abs(radius - self.road(pos)) / self.width
        self.offroad = error > 1
        speed[self.offroad] *= 0.35
        reward = (speed - 0.85 * error - 0.04 * a[:, 0] ** 2).astype(np.float32)
        self.tick += 1
        done = self.tick == self.horizon
        return (
            (self.reset() if done else self.observe()),
            reward,
            np.full(self.size, done),
        )


def evaluate(policy, size=128):
    game = Racing(size, track_seed=9031)
    obs = game.observe()
    state = game.state
    off = 0
    score = 0.0
    for _ in range(game.horizon):
        obs, r, _ = game.step(policy(obs))
        off += int(game.offroad.sum())
        score += float(r.mean())
    return {
        "mean_laps": float(state[:, 0].mean() / game.length),
        "offroad_rate": off / (size * game.horizon),
        "mean_return": score,
        "episodes": size,
    }
