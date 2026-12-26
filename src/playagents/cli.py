import argparse
import json
import platform
import statistics
import time

import numpy as np

from .game import Catch


def score(policy):
    """Greedy catch count across the Cartesian product of initial positions."""
    game = Catch(Catch.width**2)
    game.player, game.target = np.indices((game.width, game.width)).reshape(2, -1)
    obs = game.observe()
    for _ in range(game.horizon):
        obs, r, _ = game.step(policy(obs))
    return {
        "caught": int((r > 0).sum()),
        "positions": game.size,
        "random_expected_rate": 1 / game.width,
    }


def benchmark(size, steps, seed):
    game = Catch(size, seed)
    # Fixed action stream keeps policy inference and RNG for actions outside timing.
    actions = np.random.default_rng(seed).integers(game.actions, size=(64, size))

    def run(n):
        for i in range(n):
            game.step(actions[i % 64])

    run(64)
    rates = []
    for _ in range(5):
        start = time.perf_counter()
        run(steps)
        rates.append(size * steps / (time.perf_counter() - start))
    return {
        "env_steps_per_sec": round(statistics.median(rates)),
        "samples": list(map(round, rates)),
        "numpy": np.__version__,
        "platform": platform.platform(),
        "python": platform.python_version(),
    }


def positive(value):
    if int(value) < 1:
        raise argparse.ArgumentTypeError("expected a positive integer")
    return int(value)


def main():
    parser = argparse.ArgumentParser(prog="playagents")
    cmds = parser.add_subparsers(dest="command", required=True)
    bench = cmds.add_parser("bench")
    bench.add_argument("--steps", type=positive, default=2000)
    fit = cmds.add_parser("train")
    fit.add_argument("--updates", type=positive, default=40)
    fit.add_argument("--save")
    for cmd, size in [(bench, 4096), (fit, 128)]:
        cmd.add_argument("--envs", type=positive, default=size)
        cmd.add_argument("--seed", type=int, default=0)
    test = cmds.add_parser("eval")
    test.add_argument("checkpoint")
    args = parser.parse_args()
    if args.command == "bench":
        data = benchmark(args.envs, args.steps, args.seed)
    else:
        import torch

        from .ppo import Policy, train

        torch.set_num_threads(1)
        if args.command == "train":
            start = time.perf_counter()
            model = train(
                Catch(args.envs, args.seed),
                updates=args.updates,
                seed=args.seed,
                steps=32,
            )
            elapsed = time.perf_counter() - start
            total = args.envs * args.updates * 32
            data = {
                "transitions": total,
                "seconds": round(elapsed, 3),
                "train_steps_per_sec": round(total / elapsed),
                "torch": torch.__version__,
            }
            if args.save:
                torch.save(model.state_dict(), args.save)
        else:
            model = Policy(Catch.features, Catch.actions)
            model.load_state_dict(
                torch.load(args.checkpoint, map_location="cpu", weights_only=True)
            )
            model.eval()
            data = {}
        data.update(score(model.act))
    print(json.dumps({**vars(args), **data}, indent=2))
