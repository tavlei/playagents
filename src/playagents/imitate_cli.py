"""Behavior cloning from Studio races or an existing driver."""

from pathlib import Path
from time import perf_counter

import numpy as np

from . import api
from .checkpoints import atomic_file
from .drives import read_drive, teacher_examples
from .export import export_onnx
from .imitation import imitate
from .racing import Racing
from .replays import SCENARIOS, replay


def register(commands, positive, seed_value):
    parser = commands.add_parser(
        "imitate", help="Learn from Racing drives or an existing driver"
    )
    parser.add_argument(
        "drives", nargs="*", help="Driving JSON downloaded at the finish"
    )
    parser.add_argument(
        "--teacher", help="Collect examples from a trusted Racing actor"
    )
    parser.add_argument(
        "--tracks", type=positive, help="Training tracks for the teacher (default 16)"
    )
    parser.add_argument("--seed", type=seed_value, default=0)
    parser.add_argument("--epochs", type=positive, default=16)
    parser.add_argument("--save", required=True)
    parser.add_argument("--replay", help="Write a playable standalone HTML race")
    parser.add_argument("--onnx", help="Write the learned ONNX driver")


def run(args):
    if bool(args.drives) == bool(args.teacher):
        raise ValueError("provide drive files or one --teacher")
    if args.tracks is not None and not args.teacher:
        raise ValueError("--tracks requires --teacher")
    if args.onnx and Path(args.onnx).suffix.lower() != ".onnx":
        raise ValueError("choose an .onnx output file")
    if args.replay and Path(args.replay).suffix.lower() != ".html":
        raise ValueError("choose an .html replay file")
    outputs = [
        Path(path).resolve() for path in (args.save, args.replay, args.onnx) if path
    ]
    sources = {Path(path).resolve() for path in args.drives or [args.teacher]}
    if len(outputs) != len(set(outputs)) or sources.intersection(outputs):
        raise ValueError(
            "choose separate files for demonstrations, teacher and outputs"
        )
    result = {"algo": "bc", "game": "racing", "loss": []}
    if args.teacher:
        teacher = api.load(args.teacher, "racing")
        obs, actions = teacher_examples(teacher, args.tracks or 16, args.seed)
        result["teacher_metrics"] = api.evaluate(teacher, "racing")
    else:
        examples = [read_drive(path) for path in args.drives]
        states, labels, metrics = zip(*examples)
        obs, actions = np.vstack(states), np.vstack(labels)
        result["recordings"] = list(metrics)
    result["examples"] = len(obs)
    result["drives_seen"] = len(obs) // Racing.horizon
    curve = []

    def progress(epoch, actor, loss):
        result["loss"].append(loss)
        if args.replay and (
            epoch == args.epochs or epoch % max(1, args.epochs // 8) == 0
        ):
            metrics = api.evaluate(actor, "racing")
            curve.append([epoch * len(obs), metrics["mean_laps"]])

    started = perf_counter()
    actor = imitate(
        Racing, obs, actions, epochs=args.epochs, seed=args.seed, callback=progress
    )
    result["seconds"] = perf_counter() - started
    result["metrics"] = api.evaluate(actor, "racing")
    api.save(actor, args.save)
    if args.onnx:
        export_onnx(actor, Racing, args.onnx)
    if args.replay:
        from .studio_runs import template

        record = {
            "id": "imitation",
            "game": "racing",
            "status": "complete",
            "algo": "bc",
            "envs": result["drives_seen"],
            "seed": args.seed,
            "epochs": args.epochs,
            "examples": len(obs),
            "seconds": result["seconds"],
            "curve": curve,
            "metrics": result["metrics"],
            "replays": [replay(actor, i) for i in SCENARIOS],
        }
        with atomic_file(args.replay) as f:
            f.write(template(record).encode("utf8"))
    return result
