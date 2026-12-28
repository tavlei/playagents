"""Measure cloning on held-out courses as the number of recorded drives changes."""

import json
import platform
from importlib.metadata import version
from statistics import mean

import numpy as np

import playagents as pa
from playagents.drives import teacher_examples
from playagents.racing import Racing


def run():
    teacher = pa.train(pa.make("racing", num_envs=64, seed=2), seed=2, updates=40)
    result = {
        "python": platform.python_version(),
        "torch": version("torch"),
        "numpy": version("numpy"),
        "teacher": {
            "seed": 2,
            "updates": 40,
            "envs": 64,
            "metrics": pa.evaluate(teacher, "racing"),
        },
        "epochs": 16,
        "batch_size": 128,
        "training_track_seed": 123,
        "evaluation_track_seed": 9031,
        "experiments": [],
    }
    # Use nested subsets of one rollout. Drawing different-sized RNG batches
    # independently would give the first track different phases for each size.
    x, y = teacher_examples(teacher, tracks=32, seed=result["training_track_seed"])
    for tracks in [1, 4, 16, 32]:
        keep = np.arange(len(x)) % 32 < tracks
        trials = []
        for seed in range(5):
            student = pa.imitate(
                Racing, x[keep], y[keep], seed=seed, epochs=result["epochs"]
            )
            trials.append({"seed": seed, **pa.evaluate(student, "racing")})
        result["experiments"].append(
            {
                "tracks": tracks,
                "examples": int(keep.sum()),
                "runs": trials,
                "mean_laps": mean(r["mean_laps"] for r in trials),
                "offroad_rate": mean(r["offroad_rate"] for r in trials),
            }
        )
    return result


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
