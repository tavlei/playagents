"""Train in fresh processes. Check that saving and loading preserves scores."""

import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory


def cli(game, *args):
    cmd = [sys.executable, "-m", "playagents", "gym", game, *map(str, args)]
    return json.loads(subprocess.check_output(cmd, text=True))


def run():
    results = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "versions": {key: version(key) for key in ("gymnasium", "torch", "numpy")},
        "eval": {"seed": 1700, "lanes": 8, "episodes_per_lane": 2, "random_seed": 7},
        "games": {},
    }
    with TemporaryDirectory() as temp:
        path = Path(temp) / "actor.pt"
        for game, lanes, updates in (("CartPole-v1", 32, 200), ("Pendulum-v1", 4, 256)):
            study = {"lanes": lanes, "updates": updates, "runs": []}
            seeds = [0, 100, 200]
            options = []
            keys = ["seed", "actor", "loop_seconds"]
            if game == "CartPole-v1":
                seeds = list(range(0, 1000, 100))
                options = ["--select-every", 25]
                study["validation"] = {"seed": 10000, "lanes": 4, "every": 25}
                keys.extend(["last", "selected_update", "validation_seconds"])
            for seed in seeds:
                record = cli(
                    game,
                    "--envs",
                    lanes,
                    "--updates",
                    updates,
                    "--seed",
                    seed,
                    "--save",
                    path,
                    *options,
                )
                loaded = cli(game, "--load", path)
                if any(record[k] != loaded[k] for k in ("actor", "random")):
                    raise RuntimeError(
                        f"Scores changed after reload for {game} seed {seed}"
                    )
                study["algo"] = record["algo"]
                study["training_steps"] = record["training_steps"]
                study["random"] = record["random"]
                run_data = {k: record[k] for k in keys}
                if options:
                    run_data["validation_returns"] = [
                        r["mean_return"] for r in record["validation"]
                    ]
                study["runs"].append(run_data)
                print(
                    game,
                    seed,
                    record["actor"]["mean_return"],
                    file=sys.stderr,
                    flush=True,
                )
            results["games"][game] = study
    return results


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
