"""Optional Gymnasium single-environment adapter, batched in a single process."""

from contextlib import ExitStack

import numpy as np


class GymGame:
    """Own the environments created by a Gymnasium ID or zero-argument factory."""

    def __init__(self, source, num_envs=1, seed=0, *, mask_key=None, **kwargs):
        try:
            import gymnasium as gym
        except ImportError as exc:
            raise ImportError(
                "Install playagents[gym] or run with uv --extra gym."
            ) from exc

        if (
            type(num_envs) is not int
            or num_envs < 1
            or type(seed) is not int
            or seed < 0
        ):
            raise ValueError("num_envs must be positive and seed must be nonnegative")
        self.size = num_envs
        self.seed = seed
        self.mask_key = mask_key
        self._stack = ExitStack()
        self._ready = False
        self.closed = False
        self.envs = []
        try:
            seen = set()
            for _ in range(num_envs):
                env = (
                    gym.make(source, **kwargs)
                    if isinstance(source, str)
                    else source(**kwargs)
                )
                if id(env.unwrapped) in seen:
                    raise ValueError("factory must create independent environments")
                seen.add(id(env.unwrapped))
                self._stack.callback(env.close)
                self.envs.append(env)
            first = self.envs[0]
            self.observation_space = first.observation_space
            space = first.action_space
            if any(
                e.observation_space != self.observation_space or e.action_space != space
                for e in self.envs
            ):
                raise ValueError(
                    "all lanes must have identical observation and action spaces"
                )
            if not self.observation_space.is_np_flattenable:
                raise ValueError("expected a fixed-size flattenable observation space")
            self.features = int(gym.spaces.flatdim(self.observation_space))
            self._flatten = gym.spaces.flatten
            self.action_mask = None
            self.continuous = isinstance(space, gym.spaces.Box)
            if self.continuous:
                if (
                    mask_key is not None
                    or space.dtype.kind != "f"
                    or not np.isfinite(space.low).all()
                    or not np.isfinite(space.high).all()
                    or not np.all(space.high > space.low)
                ):
                    raise ValueError(
                        "expected an unmasked floating-point Box with finite nonempty ranges"
                    )
                self.actions = int(np.prod(space.shape))
                self._low = space.low.astype(np.float64)
                self._high = space.high.astype(np.float64)
                self._dtype = space.dtype
            elif isinstance(space, gym.spaces.Discrete):
                self.actions = int(space.n)
                self._offset = int(space.start)
            else:
                raise ValueError(
                    "expected Discrete or bounded floating-point Box actions"
                )
        except BaseException:
            self.close()
            raise

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.close()

    def close(self):
        self.closed = True
        self._stack.close()

    def _obs(self, raw):
        value = np.asarray(self._flatten(self.observation_space, raw), dtype=np.float32)
        if value.shape != (self.features,) or not np.isfinite(value).all():
            raise ValueError("Gymnasium returned invalid observations")
        return value

    def _mask(self, infos):
        if self.mask_key is None:
            return
        valid = np.asarray([info.get(self.mask_key) for info in infos])
        if (
            valid.shape != (self.size, self.actions)
            or not np.isin(valid, [0, 1]).all()
            or not valid.any(axis=1).all()
        ):
            raise ValueError("expected a binary valid-action mask per Gymnasium lane")
        self.action_mask = valid == 0

    def reset(self):
        if self.closed:
            raise RuntimeError("game is closed")
        self._ready = False
        results = [env.reset(seed=self.seed + i) for i, env in enumerate(self.envs)]
        obs = np.stack([self._obs(raw) for raw, _ in results])
        self._mask([info for _, info in results])
        self.truncated = np.zeros(self.size, bool)
        self.final_obs = np.zeros_like(obs)
        self._ready = True
        return obs

    def controls(self, actions):
        """Map normalized policy actions to the native Gymnasium action space."""
        x = np.asarray(actions)
        if self.continuous:
            if (
                x.shape != (self.size, self.actions)
                or not np.isfinite(x).all()
                or np.max(np.abs(x)) > 1
            ):
                raise ValueError("expected a batch of continuous controls in [-1, 1]")
            scale = (
                x.astype(np.float64).reshape((self.size, *self._low.shape)) + 1
            ) * 0.5
            return (self._low * (1 - scale) + self._high * scale).astype(self._dtype)
        if (
            x.shape != (self.size,)
            or x.dtype.kind not in "iu"
            or x.min() < 0
            or x.max() >= self.actions
        ):
            raise ValueError("invalid discrete action batch")
        if (
            self.action_mask is not None
            and self.action_mask[np.arange(self.size), x].any()
        ):
            raise ValueError("attempted a masked action")
        return x.astype(np.int64) + self._offset

    def step(self, actions):
        if self.closed or not self._ready:
            raise RuntimeError("reset an open game before stepping")
        controls = self.controls(actions)
        self._ready = False
        obs = np.empty((self.size, self.features), np.float32)
        rewards = np.empty(self.size, np.float32)
        done = np.empty(self.size, bool)
        infos = []
        for i, env in enumerate(self.envs):
            raw, rewards[i], terminated, truncated, info = env.step(controls[i])
            done[i] = terminated or truncated
            self.truncated[i] = truncated and not terminated
            if done[i]:
                self.final_obs[i] = self._obs(raw)
                raw, info = env.reset()
            obs[i] = self._obs(raw)
            infos.append(info)
        self._mask(infos)
        if not np.isfinite(rewards).all():
            raise ValueError("Gymnasium returned non-finite rewards")
        self._ready = True
        return obs, rewards, done
