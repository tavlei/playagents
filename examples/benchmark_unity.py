"""Validate a user-supplied ML-Agents 1.1.0 example player on this machine."""

import argparse
import json
import platform
import subprocess
import sys
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory

SCENES = (
    "Basic",
    "3DBall",
    "3DBallHard",
    "PushBlock",
    "Pyramids",
    "Hallway",
    "WallJump",
    "Crawler",
    "Walker",
    "Worm",
)


def trial(player, scene, *options):
    cmd = [
        sys.executable,
        "-m",
        "playagents",
        "unity",
        str(player),
        "--scene",
        scene,
        "--steps",
        "256",
        "--time-scale",
        "50",
        *map(str, options),
    ]
    if scene == "WallJump":
        cmd.append("--shared")
    result = json.loads(subprocess.check_output(cmd, text=True))
    for key in ("player", "logs", "save", "load", "onnx", "csharp"):
        result.pop(key)
    return result


def benchmark(player):
    report = {
        "system": platform.system(),
        "machine": platform.machine(),
        "python": platform.python_version(),
        "versions": {
            key: version(key)
            for key in ("numpy", "torch", "grpcio", "protobuf", "onnx", "onnxruntime")
        },
        "checks": {},
        "training": {},
    }
    for scene in SCENES:
        data = trial(player, scene, "--check-only")
        report["checks"][scene] = {
            key: data[key] for key in ("game", "check", "exchanges")
        }
        print(scene, data["check"], file=sys.stderr, flush=True)
    with TemporaryDirectory() as directory:
        for scene, updates, candidates in [("Basic", 20, 3), ("3DBall", 128, 1)]:
            actor = Path(directory) / f"{scene}.pt"
            graph = actor.with_suffix(".onnx")
            data = trial(
                player,
                scene,
                "--updates",
                updates,
                "--candidates",
                candidates,
                "--save",
                actor,
                "--onnx",
                graph,
            )
            if data["onnx_checked"] != data["actor"]["transitions"]:
                raise RuntimeError("incomplete inference comparison")
            restored = trial(player, scene, "--load", actor)
            data["reloaded_actor"] = restored["actor"]
            report["training"][scene] = data
            print(scene, data["actor"], file=sys.stderr, flush=True)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player", type=Path)
    print(json.dumps(benchmark(parser.parse_args().player), indent=2))
