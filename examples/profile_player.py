"""Compare identical, prerecorded action batches in real headless players."""

import argparse
import hashlib
import json
import sys
from contextlib import contextmanager
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter

import numpy as np

from playagents.unity import from_unity
from playagents.unity_cli import scene_path


@contextmanager
def launch(args, scene):
    if args.api_wheel is None:
        with from_unity(
            args.player, scene=scene_path(scene), seed=args.seed, time_scale=50
        ) as game:
            yield game
    else:
        from train_basic import open_player

        from playagents.ball import Ball
        from playagents.basic import Basic

        env, actions = open_player(args, scene)
        try:
            if scene == "Basic":
                game = Basic(env, actions)
                game.reset()
            else:
                game = Ball(env, actions)
            yield game
        finally:
            env.close()


def run(args, scene):
    rng = np.random.default_rng(args.seed)
    with launch(args, scene) as game:
        shape = (args.steps + 64, game.size)
        if getattr(game, "continuous", False):
            controls = rng.uniform(-1, 1, (*shape, game.actions)).astype(np.float32)
        else:
            controls = rng.integers(game.actions, size=shape)
        durations = []
        fingerprints = []
        for _ in range(3):
            game.reset()
            for action in controls[:64]:
                game.step(action)
            started = perf_counter()
            frames = [game.step(action) for action in controls[64:]]
            durations.append(perf_counter() - started)
            digest = hashlib.sha256()
            for row in frames:
                for array in row:
                    digest.update(array.tobytes())
            fingerprints.append(digest.hexdigest())
    return {
        "lanes": game.size,
        "ticks": args.steps,
        "seconds": durations,
        "median_ticks_per_second": args.steps / median(durations),
        "transitions_sha256": fingerprints,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player")
    parser.add_argument("--api-wheel", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--steps", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    if args.steps < 1:
        parser.error("steps must be positive")
    result = {
        "transport": "mlagents-envs 1.1.0" if args.api_wheel else "playagents",
        "python": sys.version.split()[0],
        "seed": args.seed,
        "versions": {key: version(key) for key in ("grpcio", "protobuf", "numpy")},
        "scenes": {name: run(args, name) for name in ("Basic", "3DBall")},
    }
    report = json.dumps(result, indent=2)
    if args.output:
        args.output.write_text(report + "\n", encoding="utf-8")
    print(report)
