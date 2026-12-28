"""Compare two equal-transition PPO recipes in the prebuilt WallJump scene."""

import argparse
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

import playagents as pa
from playagents.ppo import train
from playagents.unity_cli import evaluate, scene_path

BLOCKS = (4, 16, 32, 64, 128, 256, 512)
RECIPES = {
    "default": {"steps": 32, "lr": 0.003, "epochs": 4, "batch": 512},
    "long": {"steps": 128, "lr": 0.0003, "epochs": 3, "batch": 128},
}


def run(player, seed, name, folder):
    def launch(stream):
        return pa.from_unity(
            player,
            scene=scene_path("WallJump"),
            seed=stream,
            shared=True,
            time_scale=50,
            log=folder / f"player-{stream}.log",
        )

    def snapshot(blocks):
        return folder / f"candidate-{blocks}.pt"

    def observe(tick, model):
        if tick // 32 in BLOCKS:
            pa.save(model, snapshot(tick // 32))
            print(name, tick // 32, "blocks", file=sys.stderr, flush=True)

    settings = RECIPES[name]
    phases = {}
    with launch(seed) as game:
        lanes = game.size
        train(
            game,
            seed=seed,
            updates=BLOCKS[-1] * 32 // settings["steps"],
            callback=observe,
            timings=phases,
            **settings,
        )
    validation = {}
    for blocks in BLOCKS:
        with launch(10000) as game:
            validation[blocks] = evaluate(game, 256, pa.load(snapshot(blocks), game))
    best = max(BLOCKS, key=lambda i: validation[i]["return_per_lane"])
    result = {
        "training_seed": seed,
        "training_steps": lanes * BLOCKS[-1] * 32,
        "lanes": lanes,
        "recipe": settings,
        "phases": phases,
        "validation_seed": 10000,
        "validation": validation,
        "selected": best,
        "eval_seed": 1700,
    }
    for key in ("random", "actor"):
        with launch(1700) as game:
            actor = pa.load(snapshot(best), game) if key == "actor" else None
            result[key] = evaluate(game, 1024, actor)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--recipe", choices=tuple(RECIPES))
    args = parser.parse_args()
    if args.seed in (1700, 10000):
        parser.error("use a training seed separate from validation and evaluation")
    torch.set_num_threads(1)
    with TemporaryDirectory() as directory:
        profiles = [args.recipe] if args.recipe else RECIPES
        report = {
            label: run(args.player, args.seed, label, Path(directory))
            for label in profiles
        }
        print(json.dumps(report, indent=2))
