import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from . import api
from .api import GAMES
from .api import load as load_model
from .game import Catch
from .pursuit import Pursuit, evaluate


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


def benchmark(size, steps, seed, game_type=Catch):
    game = game_type(size, seed)
    # Fixed action stream keeps policy inference and RNG for actions outside timing.
    rng = np.random.default_rng(seed)
    actions = (
        rng.uniform(-1, 1, (64, size, 2))
        if getattr(game, "continuous", False)
        else rng.integers(game.actions, size=(64, size))
    )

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


def experiment(game, algo, envs, seed, updates, backend="python"):
    import torch

    phases = {}
    env = api.make(game, envs, seed, backend)
    steps = {"ppo": 32, "a2c": 4, "sac": 1}[algo]
    start = time.perf_counter()
    model = api.train(env, algo, updates, seed, timings=phases)
    elapsed = time.perf_counter() - start
    total = envs * updates * 32
    result = {
        "transitions": total,
        "rollout_steps": steps,
        "seconds": round(elapsed, 4),
        "train_steps_per_sec": round(total / elapsed),
        "torch": str(torch.__version__),
        "phase_seconds": phases,
        "loop_pct": {
            k: round(100 * v / sum(phases.values()), 2) for k, v in phases.items()
        },
    }
    result.update(api.evaluate(model, game))
    return model, result


def compare(envs, updates, seeds):
    runs = []
    for seed in seeds:
        for algo in ("ppo", "a2c"):
            _, result = experiment("pursuit", algo, envs, seed, updates)
            runs.append({"seed": seed, "algo": algo, **result})
    rng = np.random.default_rng(0)
    random_rate = evaluate(lambda x: rng.integers(Pursuit.actions, size=len(x)))[
        "tracking_rate"
    ]
    return {
        "game": "pursuit",
        "random_rate": random_rate,
        "runs": runs,
        "mean_tracking_rate": {
            a: statistics.mean(r["tracking_rate"] for r in runs if r["algo"] == a)
            for a in ("ppo", "a2c")
        },
    }


def main():
    parser = argparse.ArgumentParser(prog="playagents")
    cmds = parser.add_subparsers(dest="command", required=True)
    studio = cmds.add_parser("studio", help="Launch local experiment dashboard")
    studio.add_argument("--port", type=int, default=8765)
    studio.add_argument("--runs", type=Path, default=Path("runs"))
    playground = cmds.add_parser(
        "playground", help="Train both policies and write a standalone Pursuit demo"
    )
    playground.add_argument("--output", default="playground.html")
    playground.add_argument("--seed", type=int, default=0)
    bench = cmds.add_parser("bench")
    bench.add_argument("--steps", type=positive, default=2000)
    fit = cmds.add_parser("train")
    fit.add_argument("--save")
    fit.add_argument("--algo", choices=("ppo", "a2c", "sac"))
    test = cmds.add_parser("eval")
    test.add_argument("checkpoint")
    export = cmds.add_parser("export", help="Export an actor for inference")
    export.add_argument("checkpoint")
    export.add_argument("output")
    sweep = cmds.add_parser("compare", help="Run matched PPO and A2C trials on Pursuit")
    sweep.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    for cmd in (bench, fit, test, export):
        cmd.add_argument("--game", choices=GAMES, default="catch")
    for cmd in (bench, fit):
        cmd.add_argument("--backend", choices=("python", "rust"), default="python")
        cmd.add_argument("--seed", type=int, default=0)
    for cmd in (fit, sweep, playground):
        cmd.add_argument(
            "--updates",
            type=positive,
            default=40,
            help="32-tick blocks per lane (1 PPO or 8 A2C rollouts)",
        )
    for cmd in (bench, fit, sweep):
        cmd.add_argument("--envs", type=positive, default=4096 if cmd is bench else 128)
    args = parser.parse_args()
    if args.command == "studio":
        from .studio import serve

        try:
            serve(args.runs, args.port)
        except (OSError, OverflowError) as error:
            parser.error(str(error))
        return
    if args.command == "playground":
        from .playground import build

        try:
            build(args.output, args.seed, args.updates)
        except (OSError, ValueError) as error:
            parser.error(str(error))
        data = {"file": str(Path(args.output).resolve())}
    elif args.command == "bench":
        try:
            data = benchmark(
                args.envs,
                args.steps,
                args.seed,
                lambda n, seed: api.make(args.game, n, seed, args.backend),
            )
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
    elif args.command == "compare":
        data = compare(args.envs, args.updates, args.seeds)
    elif args.command == "train":
        args.algo = args.algo or ("sac" if args.game == "racing" else "ppo")
        try:
            model, data = experiment(
                args.game, args.algo, args.envs, args.seed, args.updates, args.backend
            )
        except (ValueError, RuntimeError) as error:
            parser.error(str(error))
        if args.save:
            import torch

            torch.save(model.state_dict(), args.save)
    else:
        import torch

        torch.set_num_threads(1)
        try:
            model = load_model(args.checkpoint, args.game)
        except (
            ValueError,
            KeyError,
            RuntimeError,
            OSError,
            TypeError,
            IndexError,
        ) as error:
            parser.error(str(error))
        if args.command == "export":
            if (
                Path(args.output).suffix.lower() != ".onnx"
                or Path(args.output).resolve() == Path(args.checkpoint).resolve()
            ):
                parser.error("choose a separate .onnx output file")
            from .export import export_onnx

            try:
                export_onnx(model, GAMES[args.game], args.output)
            except ImportError:
                parser.error("Install the export extra with uv sync --extra export")
        data = api.evaluate(model, args.game)
    print(json.dumps({**vars(args), **data}, indent=2))
