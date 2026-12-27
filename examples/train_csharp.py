"""Train on C# Catch, then replay the exported actor against all starting pairs."""

import json
import subprocess
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

from playagents.cli import score
from playagents.csharp import CSharpCatch
from playagents.export import export_onnx
from playagents.ppo import train


def main():
    root = Path(__file__).resolve().parents[1]
    project = root / "examples" / "CatchHost"
    subprocess.run(
        ["dotnet", "build", str(project), "-c", "Release", "--nologo"], check=True
    )
    dll = project / "bin" / "Release" / "net10.0" / "CatchHost.dll"
    output = root / "dist" / "csharp"
    output.mkdir(exist_ok=True, parents=True)
    torch.set_num_threads(1)
    phases = {}
    with CSharpCatch(dll) as env:
        model = train(env, timings=phases)
    torch.save(model.state_dict(), output / "catch.pt")
    file = output / "Catch.onnx"
    export_onnx(model, CSharpCatch, file)
    session = ort.InferenceSession(str(file), providers=["CPUExecutionProvider"])
    with CSharpCatch(dll, size=81) as game:
        obs = game.reset(exhaustive=True)
        for tick in range(8):
            actions = np.array(
                [
                    session.run(["logits"], {"observations": row[None, :]})[0].argmax()
                    for row in obs
                ]
            )
            np.testing.assert_array_equal(actions, model.act(obs))
            obs, reward, done = game.step(actions)
            np.testing.assert_array_equal(done, np.full(81, tick == 7))
    hits = int((reward > 0).sum())
    reference = score(model.act)["caught"]
    print(
        json.dumps(
            {
                "python_caught": reference,
                "csharp_onnx_caught": hits,
                "matching_actions": 648,
                "training_transitions": 163840,
                "loop_seconds": phases,
            },
            indent=2,
        )
    )
    if hits != 81 or reference != hits:
        raise SystemExit("Reference PPO must solve all 81 starts on both hosts")


if __name__ == "__main__":
    main()
