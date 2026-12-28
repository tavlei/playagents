"""Train one shared policy and compare it with random controls in fresh players."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from . import api
from .export import export_onnx
from .portable import export_csharp
from .unity import from_unity
from .unity_transport import executable
from .validation import check_game


def register(commands, positive, seed_value):
    parser = commands.add_parser(
        "unity", help="Run a trusted headless ML-Agents player"
    )
    parser.add_argument("player", help="Executable or macOS .app")
    parser.add_argument(
        "--scene", help="ML-Agents example name or full .unity asset path"
    )
    parser.add_argument(
        "--shared", action="store_true", help="Use one actor across matching behaviors"
    )
    parser.add_argument("--time-scale", type=float, default=20)
    parser.add_argument("--timeout", type=float, default=30)
    parser.add_argument("--seed", type=seed_value, default=0)
    parser.add_argument(
        "--candidates",
        type=positive,
        default=1,
        help="Train N seeds and compare on a separate validation player",
    )
    parser.add_argument("--validation-seed", type=seed_value, default=10000)
    parser.add_argument("--eval-seed", type=seed_value, default=1700)
    parser.add_argument("--algo", choices=("ppo", "a2c", "sac"))
    parser.add_argument(
        "--updates", type=positive, default=20, help="32-tick training blocks"
    )
    parser.add_argument(
        "--steps", type=positive, default=256, help="Ticks per check or evaluation"
    )
    parser.add_argument(
        "--onnx", help="Export the actor and compare ONNX actions during evaluation"
    )
    parser.add_argument("--csharp", help="Save a portable C# .zip kit")
    parser.add_argument("--logs", help="Keep player logs in this directory")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-only", action="store_true")
    mode.add_argument("--save")
    mode.add_argument("--load")


def scene_path(name):
    if name is None or name.endswith(".unity"):
        return name
    if not re.fullmatch("[a-zA-Z0-9_-]+", name):
        raise ValueError("expected an example name or a full .unity asset path")
    root = {"3DBallHard": "3DBall"}.get(name, name)
    return f"Assets/ML-Agents/Examples/{root}/Scenes/{name}.unity"


def describe(game):
    return {
        "protocol": game.player.initial.communication_version,
        "unity_package": game.player.initial.package_version,
        "behaviors": game.names,
        "sensors": list(game.sensors),
        "features": game.features,
        "continuous": game.continuous,
        "actions": game.actions,
        "branches": list(game.branches),
        "lanes": game.size,
    }


def random_actions(game, rng):
    if game.continuous:
        return rng.uniform(-1, 1, (game.size, game.actions)).astype(np.float32)
    if game.action_mask is None:
        return rng.integers(game.actions, size=game.size)
    scores = rng.random((game.size, game.actions))
    scores[game.action_mask] = -1
    return scores.argmax(1)


class Replay:
    def __init__(self, path):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(path), options, providers=["CPUExecutionProvider"]
        )
        self.checked = 0
        self.max_error = 0.0

    def act(self, obs, expected, game):
        output = np.concatenate(
            [self.session.run(None, {"observations": row[None]})[0] for row in obs]
        )
        if not np.isfinite(output).all():
            raise ValueError("ONNX returned non-finite values")
        if game.continuous:
            error = float(np.max(np.abs(output - expected)))
            self.max_error = max(self.max_error, error)
            if error > 1e-5:
                raise ValueError(f"ONNX controls differ from Torch by {error}")
        else:
            if game.action_mask is not None:
                output[game.action_mask] = -np.inf
            output = output.argmax(1)
            if not np.array_equal(output, expected):
                raise ValueError("ONNX and Torch chose different actions")
        self.checked += len(obs)
        return output


def evaluate(game, steps, actor=None, replay=None):
    """Include unfinished lanes in fixed-horizon returns and count endings separately."""
    rng = np.random.default_rng(7)
    obs = game.reset()
    totals = np.zeros(game.size)
    current = np.zeros(game.size)
    completed = []
    truncations = 0
    for _ in range(steps):
        if actor is None:
            actions = random_actions(game, rng)
        elif game.continuous:
            actions = actor.act(obs)
        else:
            actions = actor.act(obs, action_mask=game.action_mask)
        if replay is not None:
            actions = replay.act(obs, actions, game)
        obs, reward, done = game.step(actions)
        totals += reward
        current += reward
        completed.extend(current[done])
        current[done] = 0
        truncations += int(game.truncated.sum())
    return {
        "transitions": game.size * steps,
        "return_per_lane": float(totals.mean()),
        "episodes": len(completed),
        "mean_completed_return": float(np.mean(completed)) if completed else None,
        "truncations": truncations,
        "terminals": len(completed) - truncations,
    }


def run(args):
    if args.check_only and (args.onnx or args.csharp or args.algo):
        raise ValueError("--check-only cannot train or export")
    if args.load and args.algo:
        raise ValueError("--algo applies only to training")
    if args.candidates > 1:
        if args.load or args.check_only:
            raise ValueError("multiple candidates require training")
        training = range(args.seed, args.seed + args.candidates)
        if (
            args.eval_seed == args.validation_seed
            or args.eval_seed in training
            or args.validation_seed in training
        ):
            raise ValueError(
                "choose distinct training, validation and evaluation seeds"
            )
    if (
        max(args.seed + args.candidates - 1, args.eval_seed, args.validation_seed)
        >= 2**31
    ):
        raise ValueError("Unity needs nonnegative signed 32-bit seeds")
    if args.csharp and Path(args.csharp).suffix.lower() != ".zip":
        raise ValueError("choose a .zip path for the C# kit")
    if args.onnx:
        if Path(args.onnx).suffix.lower() != ".onnx":
            raise ValueError("choose an .onnx output file")
        from importlib.util import find_spec

        if not find_spec("onnx") or not find_spec("onnxruntime"):
            raise ValueError(
                "--onnx requires the export extra with ONNX and ONNX Runtime"
            )
    paths = [Path(executable(args.player))]
    paths.extend(
        Path(p).resolve() for p in (args.save, args.load, args.onnx, args.csharp) if p
    )
    if len(set(paths)) != len(paths):
        raise ValueError("choose separate player and model files")

    with TemporaryDirectory() as temp:
        logs = Path(args.logs or temp)
        logs.mkdir(parents=True, exist_ok=True)

        def launch(label, seed):
            log = (logs / f"{label}.log").resolve()
            if log in paths:
                raise ValueError("choose separate player logs")
            return from_unity(
                args.player,
                scene=scene_path(args.scene),
                seed=seed,
                shared=args.shared,
                time_scale=args.time_scale,
                timeout=args.timeout,
                log=log,
            )

        report = {}
        actor = None
        best_score = -np.inf
        trials = []
        for index in range(args.candidates):
            seed = args.seed + index
            with launch(f"training-{index}", seed) as game:
                if describe(game) != report.setdefault("game", describe(game)):
                    raise ValueError("training player changed the game configuration")
                if args.check_only:
                    report["check"] = check_game(game, steps=args.steps)
                    report["exchanges"] = game.player.exchanges
                    return report
                if args.load:
                    actor = api.load(args.load, game)
                    break
                algo = args.algo or ("sac" if game.continuous else "ppo")
                phases = {}
                candidate = api.train(
                    game, algo, updates=args.updates, seed=seed, timings=phases
                )
                trial = {"seed": seed, "loop_seconds": phases}
            if args.candidates > 1:
                with launch(f"validation-{index}", args.validation_seed) as validation:
                    if describe(validation) != report["game"]:
                        raise ValueError(
                            "validation player changed the game configuration"
                        )
                    trial["validation"] = evaluate(validation, args.steps, candidate)
                    score = trial["validation"]["return_per_lane"]
            else:
                score = 0.0
            trials.append(trial)
            if score > best_score:
                best_score = score
                actor = candidate
                report["selected_seed"] = seed

        if trials:
            report.update(
                algo=algo,
                training_steps=args.updates * 32 * game.size * args.candidates,
                trials=trials,
                loop_seconds={
                    key: sum(t["loop_seconds"][key] for t in trials) for key in phases
                },
            )
        if args.save:
            api.save(actor, args.save)
        if args.onnx:
            export_onnx(actor, game, args.onnx)
        if args.csharp:
            export_csharp(actor, game, args.csharp)
        replay = Replay(args.onnx) if args.onnx else None
        for label, policy in [("random", None), ("actor", actor)]:
            with launch(label, args.eval_seed) as test:
                if describe(test) != report["game"]:
                    raise ValueError("evaluation player changed the game configuration")
                report[label] = evaluate(
                    test, args.steps, policy, replay if policy is not None else None
                )
        if replay is not None:
            report.update(
                onnx_checked=replay.checked, onnx_max_action_error=replay.max_error
            )
        return report
