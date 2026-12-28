"""Public training entry points. An update budget is measured in 32-tick blocks."""

from . import checkpoints
from .formation import Formation
from .game import Catch
from .pursuit import Pursuit
from .racing import Racing

GAMES = {"catch": Catch, "pursuit": Pursuit, "racing": Racing, "formation": Formation}


def make(game, num_envs=128, seed=0, backend="python"):
    name = game.lower().removesuffix("-v1")
    if name not in GAMES:
        raise ValueError(f"unknown game {name}")
    if name == "racing":
        return Racing(num_envs, seed, backend=backend)
    if backend != "python":
        raise ValueError("native backend only supports racing")
    if name == "formation":
        if num_envs % 2:
            raise ValueError("formation needs pairs of agents")
        num_envs //= 2
    return GAMES[name](num_envs, seed)


def train(
    env,
    algo=None,
    updates=40,
    seed=0,
    timings=None,
    callback=None,
    *,
    checkpoint=None,
    checkpoint_every=10,
):
    """Train a new policy. One update is a block of 32 environment ticks."""
    return _train(
        env, algo, updates, seed, timings, callback, checkpoint, checkpoint_every, None
    )


def resume(
    path, updates, *, checkpoint=None, checkpoint_every=10, timings=None, callback=None
):
    """Continue a trusted training file by additional 32-tick blocks.

    No files are changed unless checkpoint is supplied. Callback tick counts
    include previously completed blocks.
    """
    initial = checkpoints.read_training(path)
    info = initial["info"]
    return _train(
        checkpoints.restore_game(initial),
        info["algo"],
        updates,
        info["seed"],
        timings,
        callback,
        checkpoint,
        checkpoint_every,
        initial,
    )


def _train(
    env, algo, updates, seed, timings, callback, checkpoint, checkpoint_every, initial
):
    import torch

    from . import ppo, sac

    if type(updates) is not int or updates < 1:
        raise ValueError("updates must be a positive integer")
    torch.set_num_threads(1)
    algo = algo or ("sac" if getattr(env, "continuous", False) else "ppo")
    snapshot = None
    if checkpoint is not None or initial is not None:
        snapshot = checkpoints.Snapshot(
            env, algo, seed, updates, checkpoint, checkpoint_every, initial
        )
    if getattr(env, "continuous", False):
        if algo not in (None, "sac"):
            raise ValueError("continuous games require SAC")
        return sac.train(
            env,
            steps=updates * 32,
            seed=seed,
            timings=timings,
            callback=callback,
            snapshot=snapshot,
        )
    if algo == "sac":
        raise ValueError("SAC requires continuous actions")
    steps = 4 if algo == "a2c" else 32
    return ppo.train(
        env,
        algo=algo or "ppo",
        steps=steps,
        updates=updates * 32 // steps,
        seed=seed,
        timings=timings,
        callback=callback,
        snapshot=snapshot,
    )


def save(model, path):
    checkpoints.write_tensor_file(model.state_dict(), path)


def load(path, game):
    from .ppo import Policy, SplitPolicy
    from .sac import Actor

    state = checkpoints.read_file(path)
    name = game.lower().removesuffix("-v1")
    if name not in GAMES:
        raise ValueError(f"unknown game {name}")
    cls = GAMES[name]
    if checkpoints.is_training(state):
        if state["info"]["game"] != name:
            raise ValueError("checkpoint does not match --game")
        state = state["state"]["actor"]
    kind = (
        Actor if cls is Racing else SplitPolicy if "value.0.weight" in state else Policy
    )
    if state["net.0.weight"].shape[1] != cls.features:
        raise ValueError("checkpoint does not match --game")
    model = kind(cls.features, cls.actions)
    model.load_state_dict(state)
    return model.eval()


def evaluate(model, game):
    from . import formation, pursuit, racing
    from .cli import score

    return {
        "catch": score,
        "pursuit": pursuit.evaluate,
        "formation": formation.evaluate,
        "racing": racing.evaluate,
    }[game.lower().removesuffix("-v1")](model.act)
