"""Small matched evaluation traces for Studio and standalone HTML playback."""

import numpy as np

from .formation import Formation
from .game import Catch
from .pursuit import Pursuit
from .racing import Racing

SCENARIOS = (73, 29, 41)


def replay(actor, seed):
    env = Racing(1, track_seed=seed)
    rng = np.random.default_rng(8)
    track = env.track[0].tolist()
    paths = []
    for driver in (None, actor):
        obs = env.reset()
        cars = env.state
        path = [cars[0, :2].tolist()]
        for _ in range(env.horizon):
            action = rng.uniform(-1, 1, (1, 2)) if driver is None else driver.act(obs)
            obs, _, _ = env.step(action)
            path.append(cars[0, :2].tolist())
        paths.append(path)
    return {"track": track, "paths": paths}


def pursuit_replay(actor, seed):
    env = Pursuit(2, seed, speed=0.055)
    rng = np.random.default_rng(8)
    env.player[1] = env.player[0]
    env.target[1] = env.target[0]
    env.velocity[1] = env.velocity[0]
    paths = [[p.tolist()] for p in env.player]
    beacon = [env.target[0].tolist()]
    for _ in range(env.horizon):
        action = actor.act(env.observe())
        action[0] = rng.integers(9)
        player, target = env.player, env.target
        env.step(action)
        for path, point in zip(paths, player):
            path.append(point.tolist())
        beacon.append(target[0].tolist())
    return {"beacon": beacon, "paths": paths}


def formation_replay(actor, seed):
    env = Formation(2, seed)
    rng = np.random.default_rng(8)
    for arr in (env.players, env.center, env.velocity, env.phi, env.slots):
        arr[1] = arr[0]
    paths = [[p.tolist()] for p in env.players]
    slots = [env.slots[0].tolist()]
    for _ in range(env.horizon):
        actions = actor.act(env.observe())
        actions[:2] = rng.integers(9, size=2)
        players, targets = env.players, env.slots
        env.step(actions)
        for path, pair in zip(paths, players):
            path.append(pair.tolist())
        slots.append(targets[0].tolist())
    return {"slots": slots, "paths": paths}


def catch_replay(actor, seed):
    env = Catch(2, seed)
    rng = np.random.default_rng(8)
    paths = [[], []]
    sparks = []
    for _ in range(4):
        env.player[1] = env.player[0]
        env.target[1] = env.target[0]
        for path in paths:
            path.append(int(env.player[0]))
        sparks.append(int(env.target[0]))
        for _ in range(env.horizon):
            actions = actor.act(env.observe())
            actions[0] = rng.integers(3)
            players = env.player
            env.step(actions)
            for path, position in zip(paths, players):
                path.append(int(position))
    return {"sparks": sparks, "paths": paths}


RENDERS = {
    "racing": replay,
    "pursuit": pursuit_replay,
    "formation": formation_replay,
    "catch": catch_replay,
}
METRICS = {
    "racing": "mean_laps",
    "pursuit": "tracking_rate",
    "formation": "trained",
    "catch": "caught",
}
