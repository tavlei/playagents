"""Train the demo runs with the installed wheel inside a fresh candidate folder."""

import json
import platform
import shutil
import sys
import zipfile
from importlib.metadata import version
from pathlib import Path

import numpy as np
import onnxruntime as ort

import playagents as pa
from playagents.playground import build
from playagents.studio import Studio


def seed(studio, game, algo, count):
    key = studio.start(game=game, algo=algo, seed=0, envs=count, updates=40)
    studio.worker.join()
    row = studio.runs[key]
    if row["status"] != "complete":
        raise RuntimeError(f"{game} failed to train")
    directory = studio.folder / key
    name = "race" if game == "racing" else game
    shutil.copyfile(directory / f"{name}.html", f"{game.title()}.html")
    actor = pa.load(directory / "actor.pt", game)
    metrics = pa.evaluate(actor, game)
    if metrics != row["metrics"]:
        raise RuntimeError(f"{game} actor failed to reproduce its evaluation")
    ckpt = directory / "training.ckpt"
    if pa.checkpoint_info(ckpt)["updates"] != 40:
        raise RuntimeError(f"{game} incomplete training state")
    obs = pa.make(game, num_envs=16, seed=908).reset()
    np.testing.assert_array_equal(pa.load(ckpt, game).act(obs), actor.act(obs))
    with zipfile.ZipFile(directory / "csharp.zip") as kit:
        header = json.loads(kit.read("policy.json"))
        if header["features"] != obs.shape[1] or kit.testzip() is not None:
            raise RuntimeError(f"{game} C# kit is incomplete")
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(directory / "actor.onnx"), options, providers=["CPUExecutionProvider"]
    )
    actions = np.concatenate(
        [session.run(None, {"observations": x[None]})[0] for x in obs]
    )
    if game == "racing":
        np.testing.assert_allclose(actor.act(obs), actions, atol=1.0e-5)
    else:
        np.testing.assert_array_equal(actor.act(obs), actions.argmax(1))
    print(game, metrics, flush=True)
    return {
        "id": key,
        "algo": algo,
        "lanes": count,
        "seed": 0,
        "blocks": 40,
        "metrics": metrics,
    }


def main():
    if not Path(pa.__file__).resolve().is_relative_to(Path(sys.prefix).resolve()):
        raise RuntimeError("Build examples from the installed wheel")
    studio = Studio("runs")
    if len(studio.runs) != 1:
        raise RuntimeError("Expected an empty output folder")
    runs = {}
    for game, algo, lanes in [
        ("catch", "ppo", 128),
        ("pursuit", "ppo", 128),
        ("formation", "ppo", 128),
        ("racing", "sac", 64),
    ]:
        runs[game] = seed(studio, game, algo, lanes)
    build(Path("Playground.html"), seed=0, updates=40)
    if len(Studio("runs").runs) != 5:
        raise RuntimeError("The generated history did not reload")
    report = {
        "python": platform.python_version(),
        "platform": platform.system(),
        "machine": platform.machine(),
        "versions": {
            package: version(package)
            for package in [
                "playagents",
                "torch",
                "numpy",
                "onnx",
                "onnxruntime",
                "gymnasium",
                "protobuf",
                "grpcio",
            ]
        },
        "runs": runs,
        "checks": [
            "Reloaded actors reproduce recorded metrics",
            "Training files contain all 40 blocks",
            "Checkpoint and actor controls match on 16 lanes",
            "ONNX controls match on 16 lanes within 1e-5 or exact discrete action",
            "C# kits have matching feature counts and intact files",
            "Studio history reopens",
        ],
    }
    Path("verification.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
