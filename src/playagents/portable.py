"""Export a standalone C# actor and a versioned, data-only float32 policy."""

import json
import math
import struct
import zipfile
from importlib.metadata import PackageNotFoundError, distribution
from importlib.resources import files
from pathlib import Path

import numpy as np

from .checkpoints import atomic_file
from .export import layers

README = """# PlayAgents C# actor

Extract the ZIP. Keep one copy of PortableActor.cs in your game and a separate
.bytes file per policy. Use the same observation order, units and preprocessing
as training. The fixed policy is deterministic. The runtime reuses its buffers,
so create one actor per concurrent caller.

Load once in C# with new PlayAgents.PortableActor(File.ReadAllBytes(path)).
In Unity, import the .bytes file as a TextAsset, then pass asset.bytes to
the constructor. This class has no Unity or Python dependencies.

- Fill a float[actor.Features] input for one agent.
- For continuous actions, call actor.Predict(input, controls) with a
  float[actor.Actions] buffer. Rescale normalized controls from [-1, 1]
  to the ranges expected by the game.
- For discrete actions, call actor.DecideDiscrete(input, choices, blocked)
  with int[actor.BranchCount]. The return value is the flat action index.
  Omit blocked to allow every choice. Otherwise pass a bool[actor.MaskLength]
  with true for forbidden choices, concatenated in branch order.
  Discrete indices start at zero. Add any environment-specific offsets.

Check policy.json for dimensions and a test input. The kit contains neither
the simulation nor a trainer. Only load trusted models.
"""


def _license():
    try:
        text = distribution("playagents").read_text("licenses/LICENSE")
        if text:
            return text
    except PackageNotFoundError:
        pass
    return (Path(__file__).resolve().parents[2] / "LICENSE").read_text(encoding="utf8")


def export_csharp(model, game, path):
    """Write a portable .zip with a small C# reader, weights and test vector."""
    if Path(path).suffix.lower() != ".zip":
        raise ValueError("choose a .zip path for the C# kit")
    features, actions = int(game.features), int(game.actions)
    continuous = bool(getattr(game, "continuous", False))
    if continuous != bool(getattr(model, "continuous", False)):
        raise ValueError("model and game action types differ")
    branches = (
        ()
        if continuous
        else tuple(int(n) for n in getattr(game, "branches", (actions,)))
    )
    if not continuous and (
        not branches
        or len(branches) > 32
        or min(branches) < 1
        or math.prod(branches) != actions
    ):
        raise ValueError("invalid discrete branch sizes")
    payload = bytearray(
        struct.pack("<8s4i", b"PA-DENSE", 1, features, actions, len(branches))
    )
    for width in branches:
        payload.extend(struct.pack("<i", width))
    sample = np.linspace(-0.5, 0.5, features, dtype=np.float32)
    predicted = sample
    for i, (weight, bias) in enumerate(layers(model, actions)):
        expected = ((64, features), (64, 64), (actions, 64))[i]
        if weight.shape != expected or bias.shape != (expected[0],):
            raise ValueError("unexpected dense layer dimensions")
        for array in (weight, bias):
            payload.extend(array.astype("<f4", copy=False).tobytes())
        predicted = weight @ predicted + bias
        if i < 2 or continuous:
            predicted = np.tanh(predicted)
    description = {
        "format": "PA-DENSE",
        "version": 1,
        "features": features,
        "actions": actions,
        "continuous": continuous,
        "branches": branches,
        "output": "controls" if continuous else "logits",
        "test": {"input": sample.tolist(), "output": predicted.tolist()},
    }
    source = (files("playagents") / "PortableActor.cs").read_bytes()
    with atomic_file(path) as out, zipfile.ZipFile(out, "w") as archive:
        for name, data in [
            ("PortableActor.cs", source),
            ("policy.bytes", payload),
            ("policy.json", json.dumps(description, indent=2, allow_nan=False) + "\n"),
            ("README.md", README),
            ("LICENSE", _license()),
        ]:
            item = zipfile.ZipInfo(name)
            item.compress_type = zipfile.ZIP_DEFLATED
            item.external_attr = 0o100644 << 16
            archive.writestr(item, data)
