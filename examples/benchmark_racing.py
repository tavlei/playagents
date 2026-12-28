"""Matched training budgets, alternating backend order, compilation excluded."""

import json
import platform
import subprocess
import time

import numpy as np
import torch

from playagents import evaluate, make, train
from playagents.cli import benchmark
from playagents.racing import evaluate as score


def main():
    rng = np.random.default_rng(12)
    report = {
        "machine": platform.machine(),
        "platform": platform.system(),
        "python": platform.python_version(),
        "torch": str(torch.__version__),
        "numpy": np.__version__,
        "rust": subprocess.check_output(["rustc", "--version"], text=True).strip(),
        "random": score(lambda x: rng.uniform(-1, 1, (len(x), 2))),
        "trials": [],
        "simulation": {},
    }
    backends = ["python", "rust"]
    for backend in backends:
        train(make("racing", 64, backend=backend), updates=1)
        report["simulation"][backend] = benchmark(
            1024, 1024, 0, lambda n, s, b=backend: make("racing", n, s, b)
        )
    for seed in range(3):
        for backend in backends:
            env = make("racing", 64, seed, backend)
            phases = {}
            start = time.perf_counter()
            model = train(env, updates=40, seed=seed, timings=phases)
            elapsed = time.perf_counter() - start
            report["trials"].append(
                {
                    "backend": backend,
                    "seed": seed,
                    "steps": 81920,
                    "seconds": elapsed,
                    "phases": phases,
                    **evaluate(model, "racing"),
                }
            )
        backends.reverse()
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
