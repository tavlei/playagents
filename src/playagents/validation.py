"""Checks shared by user-supplied games, adapters and training loops."""

import numpy as np


def check_mask(mask, rows, actions):
    if mask is None:
        return None
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.shape != (rows, actions):
        raise ValueError(
            "action_mask must be a boolean matrix [lanes, actions], True means blocked"
        )
    if mask.all(axis=1).any():
        raise ValueError("action_mask blocks every action in at least one lane")
    return mask


def timeouts(game, done):
    truncated = getattr(game, "truncated", None)
    if truncated is None:
        return None
    if (
        not isinstance(truncated, np.ndarray)
        or truncated.dtype != np.bool_
        or truncated.shape != done.shape
        or np.any(truncated & ~done)
    ):
        raise ValueError("truncated must be a boolean subset of done")
    if not truncated.any():
        return None
    final = getattr(game, "final_obs", None)
    if (
        not isinstance(final, np.ndarray)
        or final.shape != (game.size, game.features)
        or final.dtype != np.float32
        or not np.isfinite(final[truncated]).all()
    ):
        raise ValueError(
            "truncated lanes need final_obs with finite float32 observations"
        )
    return truncated


def _array(value, shape, dtype, label):
    if (
        not isinstance(value, np.ndarray)
        or value.shape != shape
        or value.dtype != dtype
        or not np.isfinite(value).all()
    ):
        raise ValueError(
            f"{label} must be a finite {np.dtype(dtype)} array of shape {shape}"
        )
    if any(s < 0 for s in value.strides):
        raise ValueError(f"{label} has a negative stride. Return a copy.")


def check_game(game, *, steps=64, seed=0):
    """Exercise a batch with legal random controls. Mutates and resets the game."""
    if type(steps) is not int or steps < 1:
        raise ValueError("steps must be a positive integer")
    for name in ("size", "features", "actions"):
        value = getattr(game, name, None)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, np.integer))
            or value < 1
        ):
            raise ValueError(f"{name} must be a positive integer")
    rng = np.random.default_rng(seed)
    n = game.size
    continuous = getattr(game, "continuous", False)
    if not isinstance(continuous, (bool, np.bool_)):
        raise TypeError("continuous must be a boolean")
    obs = game.reset()
    _array(obs, (n, game.features), np.float32, "reset observation")
    completed = 0
    interrupted = 0
    prior = []
    for _ in range(steps):
        mask = check_mask(getattr(game, "action_mask", None), n, game.actions)
        if continuous:
            if mask is not None:
                raise ValueError("action_mask applies to discrete games only")
            act = rng.uniform(-1, 1, (n, game.actions)).astype(np.float32)
        else:
            scores = rng.random((n, game.actions))
            if mask is not None:
                scores[mask] = -1
            act = scores.argmax(1)
        before = [(item, item.copy()) for item in (obs, act, *prior)]
        obs, reward, done = game.step(act)
        if any(not np.array_equal(item, frozen) for item, frozen in before):
            raise ValueError(
                "step mutated an earlier observation, action, reward or terminal flag"
            )
        _array(obs, (n, game.features), np.float32, "step observation")
        _array(reward, (n,), np.float32, "reward")
        _array(done, (n,), np.bool_, "done")
        if any(
            np.shares_memory(item, old)
            for item in (obs, reward, done)
            for old, _ in before
        ):
            raise ValueError("step reused an earlier buffer. Return fresh arrays.")
        prior = [reward, done]
        completed += int(done.sum())
        truncated = timeouts(game, done)
        if truncated is not None:
            interrupted += int(truncated.sum())
    _array(game.reset(), (n, game.features), np.float32, "reset observation")
    return {
        "lanes": int(n),
        "transitions": int(n * steps),
        "episodes": completed,
        "truncations": interrupted,
        "continuous": bool(continuous),
    }


def evaluate_game(model, game, episodes_per_lane=1, max_steps=10000):
    """Score the same number of complete episodes per lane, including time limits."""
    if (
        type(episodes_per_lane) is not int
        or episodes_per_lane < 1
        or type(max_steps) is not int
        or max_steps < 1
    ):
        raise ValueError("episodes_per_lane and max_steps must be positive integers")
    n = game.size
    obs = game.reset()
    completed = np.zeros(n, dtype=np.int64)
    returns = np.zeros(n)
    lengths = np.zeros(n, dtype=np.int64)
    samples = []
    durations = []
    interrupted = 0
    for _ in range(max_steps):
        mask = getattr(game, "action_mask", None)
        actions = model.act(obs) if mask is None else model.act(obs, action_mask=mask)
        obs, rewards, done = game.step(actions)
        returns += rewards
        lengths += 1
        valid = done & (completed < episodes_per_lane)
        samples.extend(returns[valid])
        durations.extend(lengths[valid])
        timeout = timeouts(game, done)
        if timeout is not None:
            interrupted += int((valid & timeout).sum())
        returns[done] = 0
        lengths[done] = 0
        completed += valid
        if (completed == episodes_per_lane).all():
            return {
                "episodes": len(samples),
                "mean_return": float(np.mean(samples)),
                "std_return": float(np.std(samples)),
                "mean_length": float(np.mean(durations)),
                "truncations": interrupted,
            }
    raise ValueError(
        f"Only {len(samples)} of {n * episodes_per_lane} episodes completed. Increase max_steps."
    )
