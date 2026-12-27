"""Generate an offline playground with real Pursuit policies."""

import json
from pathlib import Path

import torch

from .export import layers
from .ppo import train
from .pursuit import Pursuit


def build(path, seed=0, updates=40):
    path = Path(path)
    if path.suffix.lower() != ".html":
        raise ValueError("choose an .html output file")
    torch.set_num_threads(1)
    weights = []
    for algo, steps in [("ppo", 32), ("a2c", 4)]:
        actor = train(
            Pursuit(128, seed),
            seed=seed,
            updates=updates * 32 // steps,
            steps=steps,
            algo=algo,
        )
        weights.append([[w.tolist(), b.tolist()] for w, b in layers(actor, 9)])
    template = Path(__file__).with_name("playground.html").read_text(encoding="utf8")
    html = (
        template.replace("__WEIGHTS__", json.dumps(weights, separators=(",", ":")))
        .replace("__SEED__", str(seed))
        .replace("__STEPS__", f"{updates * 4096:,}")
    )
    path.write_text(html, encoding="utf8")
