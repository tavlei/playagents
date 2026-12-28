"""Atomic actor files and opt-in resumable CPU training snapshots.

The environment schema is explicit so checkpoints never pickle a game object,
a native library, a callback or a partially initialized replay allocation.
"""

import json
import os
import pickle
import tempfile
from contextlib import contextmanager
from pathlib import Path

from .formation import Formation
from .game import Catch
from .pursuit import Pursuit
from .racing import Racing

_FORMAT = "playagents-training-v1"
_FIELDS = {
    Catch: ("catch", ("player", "target"), ()),
    Pursuit: ("pursuit", ("player", "target", "velocity"), ("speed",)),
    Formation: ("formation", ("players", "center", "velocity", "phi", "slots"), ()),
    Racing: ("racing", ("track", "state"), ("track_seed", "backend")),
}


@contextmanager
def atomic_file(path):
    """Commit a sibling temporary file only after the writer succeeds."""
    dest = Path(path)
    if dest.is_dir():
        raise IsADirectoryError(str(dest))
    descriptor, temporary = tempfile.mkstemp(dir=dest.parent, prefix=".playagents-")
    try:
        with os.fdopen(descriptor, "wb") as out:
            yield out
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, dest)
    finally:
        Path(temporary).unlink(missing_ok=True)


def write_tensor_file(data, path):
    import torch

    with atomic_file(path) as f:
        torch.save(data, f)


def read_file(path):
    import torch

    try:
        data = torch.load(path, map_location="cpu", weights_only=True)
    except (
        EOFError,
        RuntimeError,
        pickle.UnpicklingError,
        IndexError,
        ValueError,
    ) as exc:
        raise ValueError(
            "Cannot read checkpoint. Use an intact PlayAgents file."
        ) from exc
    if not isinstance(data, dict):
        raise TypeError("Expected an actor state dict or training checkpoint")
    return data


def is_training(data):
    return data.get("format") == _FORMAT


def read_training(path):
    data = read_file(path)
    if not is_training(data):
        raise ValueError(
            "Expected a PlayAgents training checkpoint. Actor weights alone cannot resume training."
        )
    try:
        info = data["info"]
        if not isinstance(info, dict) or any(
            type(info[k]) is not int or info[k] < 1 for k in ("envs", "updates")
        ):
            raise ValueError("Invalid training counters")
        if info["game"] not in {spec[0] for spec in _FIELDS.values()}:
            raise ValueError("Unknown checkpoint game")
        if info["algo"] not in (
            ("sac",) if info["game"] == "racing" else ("ppo", "a2c")
        ):
            raise ValueError("Unexpected algorithm for checkpoint game")
        if not isinstance(data["state"], dict) or "actor" not in data["state"]:
            raise ValueError("Missing training state")
    except (KeyError, TypeError) as exc:
        raise ValueError("Incomplete training checkpoint") from exc
    return data


def checkpoint_info(path):
    """Return game, algorithm, lane count, seed and completed 32-tick blocks."""
    return read_training(path)["info"]


def restore_game(data):
    from .api import GAMES

    cls = GAMES[data["info"]["game"]]
    info = data["info"]
    size = info["envs"]
    if cls is Formation:
        if size % 2:
            raise ValueError("Formation requires pairs")
        size //= 2
    _, fields, options = _FIELDS[cls]
    kwargs = {k: data["options"][k] for k in options}
    env = cls(size, seed=0, **kwargs)
    for key in fields:
        value = data["arrays"][key].numpy()
        expected = getattr(env, key)
        if value.shape != expected.shape or value.dtype != expected.dtype:
            raise ValueError(f"Invalid checkpoint array {key}")
        setattr(env, key, value.copy())
    env.rng.bit_generator.state = json.loads(data["rng"])
    env.tick = data["tick"]
    if env.tick != info["updates"] * 32 % env.horizon:
        raise ValueError("Inconsistent checkpoint tick")
    return env


class Snapshot:
    """A snapshot is synchronous and taken only between complete gradient steps."""

    def __init__(self, game, algo, seed, updates, path, every, initial=None):
        if type(game) not in _FIELDS:
            raise ValueError(
                "Resumable checkpoints currently support built-in games only"
            )
        if type(every) is not int or every < 1:
            raise ValueError("checkpoint_every must be a positive integer")
        self.game = game
        self.algo = algo
        self.seed = seed
        self.path = path
        self.every = every
        self.initial = initial
        self.offset = 0 if initial is None else initial["info"]["updates"] * 32
        self.end = self.offset + updates * 32

    def due(self, tick):
        return self.path is not None and (
            tick == self.end or tick % (32 * self.every) == 0
        )

    def restore(self, **objects):
        import torch

        if self.initial is None:
            return self.game.reset()
        state = self.initial["state"]
        for name, obj in objects.items():
            obj.load_state_dict(state[name])
        torch.set_rng_state(self.initial["torch_rng"])
        self.initial = None
        return self.game.observe()

    def write(self, tick, *, replay=None, **objects):
        import torch

        game = self.game
        name, fields, options = _FIELDS[type(game)]
        state = {k: v.state_dict() for k, v in objects.items()}
        if replay is not None:
            # torch.save preserves backing storages, including any unused tail.
            state["replay"] = replay[: min(len(replay), tick * game.size)].clone()
        data = {
            "format": _FORMAT,
            "info": {
                "game": name,
                "envs": game.size,
                "algo": self.algo,
                "seed": int(self.seed),
                "updates": tick // 32,
            },
            "tick": game.tick,
            "rng": json.dumps(game.rng.bit_generator.state),
            "torch_rng": torch.get_rng_state(),
            "arrays": {k: torch.from_numpy(getattr(game, k).copy()) for k in fields},
            "options": {k: getattr(game, k) for k in options},
            "state": state,
        }
        write_tensor_file(data, self.path)
