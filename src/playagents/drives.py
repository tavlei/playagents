"""Replay browser demonstrations or collect new state/action pairs from a teacher."""

import json
from pathlib import Path

import numpy as np

from .racing import Racing


def _numbers(value, shape, low, high, field):
    array = np.asarray(value)
    if (
        array.shape != shape
        or array.dtype.kind not in "fiu"
        or not np.isfinite(array).all()
        or (array < low).any()
        or (array > high).any()
    ):
        raise ValueError(f"invalid {field} in drive")
    return array.astype(np.float64)


def read_drive(path):
    """Reconstruct observations from a 128-tick Studio recording with no trusted state."""
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 65536:
        raise ValueError("expected a Studio driving recording up to 64 KiB")
    try:
        data = json.loads(path.read_text(encoding="utf8"))
    except RecursionError as exc:
        raise ValueError("invalid drive file") from exc
    return replay_drive(data)


def replay_drive(data):
    """Convert one recording into supervised examples and recompute the score."""
    try:
        if not isinstance(data, dict) or data.get("format") != "playagents.racing.v1":
            raise ValueError("expected a playagents.racing.v1 drive")
        road = _numbers(data["track"], (Racing.length,), 0.25, 1.2, "track")
        radius = float(
            _numbers(data["initial_radius"], (), 0.25, 1.2, "starting radius")
        )
        actions = _numbers(data["actions"], (Racing.horizon, 2), -1, 1, "actions")
    except (KeyError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("incomplete Studio recording") from exc

    game = Racing(1)
    game.track[0] = road
    state = game.state
    state[0, 1] = radius
    obs = game.observe()
    total = off = 0
    observations = []
    for action in actions:
        observations.append(obs[0])
        obs, r, _ = game.step(action[None, :])
        total += float(r[0])
        off += int(game.offroad[0])
    stats = {
        "laps": float(state[0, 0] / Racing.length),
        "offroad_ticks": off,
        "return": total,
    }
    return np.stack(observations), actions.astype(np.float32), stats


def teacher_examples(actor, tracks=16, seed=0):
    """Collect one rollout on each independent procedural training track."""
    if type(tracks) is not int or tracks < 1:
        raise ValueError("tracks must be a positive integer")
    game = Racing(tracks, track_seed=seed)
    obs = game.observe()
    states = []
    actions = []
    for _ in range(game.horizon):
        states.append(obs)
        batch = actor.act(obs)
        actions.append(batch.copy())
        obs, _, _ = game.step(batch)
    return np.vstack(states), np.vstack(actions)
