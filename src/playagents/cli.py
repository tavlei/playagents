import argparse
import json
import platform
import statistics
import time
from pathlib import Path

import numpy as np

from . import __version__, api
from .api import GAMES
from .api import load as load_model
from .checkpoints import checkpoint_info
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


def experiment(
    game,
    algo,
    envs,
    seed,
    updates,
    backend="python",
    *,
    checkpoint=None,
    checkpoint_every=10,
):
    import torch

    phases = {}
    env = api.make(game, envs, seed, backend)
    steps = {"ppo": 32, "a2c": 4, "sac": 1}[algo]
    start = time.perf_counter()
    model = api.train(
        env,
        algo,
        updates,
        seed,
        timings=phases,
        checkpoint=checkpoint,
        checkpoint_every=checkpoint_every,
    )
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


def seed_value(raw):
    value = int(raw)
    if not 0 <= value <= 2**63 - 1:
        raise argparse.ArgumentTypeError("seed must be an integer from 0 to 2^63 - 1")
    return value


def main():
    parser = argparse.ArgumentParser(prog="playagents")
    parser.add_argument(
        "--version", action="version", version=f"%(prog)s {__version__}"
    )
    cmds = parser.add_subparsers(dest="command", required=True)
    from . import imitate_cli, unity_cli

    imitate_cli.register(cmds, positive, seed_value)
    unity_cli.register(cmds, positive, seed_value)
    gym = cmds.add_parser(
        "gym", help="Check, train or evaluate a trusted Gymnasium environment"
    )
    gym.add_argument("id", help="Registered single-environment ID")
    gym.add_argument("--algo", choices=("ppo", "a2c", "sac"))
    gym.add_argument("--seed", type=seed_value, default=0)
    gym.add_argument("--envs", type=positive, default=16)
    gym.add_argument("--updates", type=positive, default=160)
    gym.add_argument(
        "--select-every",
        type=positive,
        help="Validate every N training blocks and keep the best actor",
    )
    gym.add_argument("--validation-seed", type=seed_value, default=10000)
    gym.add_argument("--eval-seed", type=seed_value, default=1700)
    gym.add_argument("--eval-envs", type=positive, default=8)
    gym.add_argument(
        "--episodes",
        type=positive,
        default=2,
        help="Episodes scored per evaluation lane",
    )
    gym.add_argument(
        "--max-steps",
        type=positive,
        default=10000,
        help="Evaluation tick budget per requested episode",
    )
    mode = gym.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--save")
    mode.add_argument("--load")
    studio = cmds.add_parser("studio", help="Launch local experiment dashboard")
    studio.add_argument(
        "--port",
        type=int,
        default=8765,
        help="Loopback port or 0 to choose an available port",
    )
    studio.add_argument(
        "--open",
        dest="open_browser",
        action="store_true",
        help="Open Studio in the default browser, or reuse the active session for this runs folder",
    )
    studio.add_argument("--runs", type=Path, default=Path("runs"))
    playground = cmds.add_parser(
        "playground", help="Train both policies and write a standalone Pursuit demo"
    )
    playground.add_argument("--output", default="playground.html")
    playground.add_argument("--seed", type=seed_value, default=0)
    bench = cmds.add_parser("bench")
    bench.add_argument("--steps", type=positive, default=2000)
    fit = cmds.add_parser("train")
    continuation = cmds.add_parser(
        "resume", help="Continue a built-in game training checkpoint"
    )
    continuation.add_argument("source")
    continuation.add_argument(
        "--updates", required=True, type=positive, help="Additional 32-tick blocks"
    )
    for cmd in (fit, continuation):
        cmd.add_argument("--save", help="Final actor weights for inference")
        cmd.add_argument(
            "--checkpoint",
            help="Write resumable state here, including optimizer and environment",
        )
        cmd.add_argument(
            "--checkpoint-every",
            type=positive,
            default=10,
            help="Checkpoint interval in blocks, plus the final block",
        )
    fit.add_argument("--algo", choices=("ppo", "a2c", "sac"))
    test = cmds.add_parser("eval")
    test.add_argument("checkpoint")
    export = cmds.add_parser("export", help="Export an actor for inference")
    export.add_argument("checkpoint")
    export.add_argument(
        "output", help="Use .onnx for an ONNX graph or .zip for the C# kit"
    )
    sweep = cmds.add_parser("compare", help="Run matched PPO and A2C trials on Pursuit")
    sweep.add_argument("--seeds", type=seed_value, nargs="+", default=[0, 1, 2])
    for cmd in (bench, fit, test, export):
        cmd.add_argument("--game", choices=GAMES, default="catch")
    for cmd in (bench, fit):
        cmd.add_argument("--backend", choices=("python", "rust"), default="python")
        cmd.add_argument("--seed", type=seed_value, default=0)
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
    try:
        run(args, parser)
    except (OSError, ValueError, RuntimeError, OverflowError) as exc:
        parser.error(str(exc))
    except KeyboardInterrupt:
        parser.exit(
            130, "Interrupted. Only previously committed files have been saved.\n"
        )


def run(args, parser):
    if args.command == "studio":
        from .studio import serve

        serve(args.runs, args.port, open_browser=args.open_browser)
        return
    if args.command == "imitate":
        from . import imitate_cli

        try:
            data = imitate_cli.run(args)
        except ImportError:
            parser.error("Install the export extra to save an ONNX driver")
    elif args.command == "unity":
        from . import unity_cli

        try:
            data = unity_cli.run(args)
        except ImportError as exc:
            parser.error(str(exc))
    elif args.command == "gym":
        from . import gym_cli

        if args.select_every and (args.load or args.check_only):
            parser.error("--select-every requires training")
        if args.load and args.algo:
            parser.error("choose the algorithm when training, not with --load")
        data = gym_cli.run(args)
    elif args.command == "playground":
        from .playground import build

        build(args.output, args.seed, args.updates)
        data = {"file": str(Path(args.output).resolve())}
    elif args.command == "bench":
        data = benchmark(
            args.envs,
            args.steps,
            args.seed,
            lambda n, seed: api.make(args.game, n, seed, args.backend),
        )
    elif args.command == "compare":
        data = compare(args.envs, args.updates, args.seeds)
    elif args.command in ("train", "resume"):
        outputs = [
            Path(path).resolve()
            for path in (args.checkpoint, getattr(args, "source", None))
            if path
        ]
        if args.save and Path(args.save).resolve() in outputs:
            parser.error("choose distinct actor and training checkpoint paths")
        for path in (args.checkpoint, args.save):
            if path and (Path(path).is_dir() or not Path(path).parent.is_dir()):
                parser.error(f"invalid output path {path}")
        options = {
            "checkpoint": args.checkpoint,
            "checkpoint_every": args.checkpoint_every,
        }
        if args.command == "train":
            args.algo = args.algo or ("sac" if args.game == "racing" else "ppo")
            model, data = experiment(
                args.game,
                args.algo,
                args.envs,
                args.seed,
                args.updates,
                args.backend,
                **options,
            )
        else:
            if not (args.save or args.checkpoint):
                parser.error(
                    "resume needs --save or --checkpoint to keep the new policy"
                )
            try:
                info = checkpoint_info(args.source)
                model = api.resume(args.source, args.updates, **options)
            except (TypeError, KeyError, IndexError, AttributeError) as exc:
                parser.error(f"invalid training checkpoint ({exc})")
            data = {
                "game": info["game"],
                "algo": info["algo"],
                "envs": info["envs"],
                "seed": info["seed"],
                "completed_updates": info["updates"] + args.updates,
                "transitions": args.updates * info["envs"] * 32,
                **api.evaluate(model, info["game"]),
            }
        if args.save:
            api.save(model, args.save)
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
            AttributeError,
        ) as error:
            parser.error(str(error))
        if args.command == "export":
            if (
                Path(args.output).suffix.lower() not in (".onnx", ".zip")
                or Path(args.output).resolve() == Path(args.checkpoint).resolve()
            ):
                parser.error("choose a separate .onnx or .zip output file")
            from .export import export_onnx
            from .portable import export_csharp

            writer = (
                export_csharp
                if Path(args.output).suffix.lower() == ".zip"
                else export_onnx
            )
            try:
                writer(model, GAMES[args.game], args.output)
            except ImportError:
                parser.error("Install the export extra with uv sync --extra export")
        data = api.evaluate(model, args.game)
    print(json.dumps({**vars(args), **data}, indent=2))
