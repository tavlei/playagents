"""Drive a trusted Unity player with compiled C# decisions, cross-checked by Torch."""

import argparse
import json
import struct
import subprocess
import tempfile
import zipfile
from pathlib import Path

import numpy as np

import playagents as pa
from playagents.unity_cli import evaluate, scene_path

HOST = Path(__file__).resolve().parent / "PolicyHost"


class Portable:
    """Test bridge only. Game code can call PortableActor directly."""

    def __init__(self, dll, weights, game, reference):
        self.game = game
        self.reference = reference
        self.checked = 0
        self.max_error = 0.0
        self.proc = subprocess.Popen(
            ["dotnet", str(dll), str(weights)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )

    def __enter__(self):
        return self

    def __exit__(self, kind, *args):
        try:
            self.proc.stdin.write(struct.pack("<i", 0))
            self.proc.stdin.close()
            status = self.proc.wait(timeout=5)
            if status and kind is None:
                raise RuntimeError(f"policy host stopped with status {status}")
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self.proc.kill()
            self.proc.wait()
            if kind is None:
                raise
        finally:
            self.proc.stdout.close()

    def _batch(self, observations, blocked):
        count = len(observations)
        data = bytearray(struct.pack("<i", count))
        for i, row in enumerate(observations):
            data.extend(np.asarray(row, dtype="<f4").tobytes())
            if blocked is not None:
                data.extend(blocked[i].tobytes())
        self.proc.stdin.write(data)
        self.proc.stdin.flush()
        width = self.game.actions if self.game.continuous else len(self.game.branches)
        length = 4 * width * count
        result = self.proc.stdout.read(length)
        if len(result) != length:
            raise RuntimeError("incomplete C# response")
        return np.frombuffer(
            result, dtype="<f4" if self.game.continuous else "<i4"
        ).reshape(count, width)

    def act(self, x, *, action_mask=None):
        blocked = None
        if not self.game.continuous:
            branches = self.game.branches
            blocked = np.zeros((len(x), sum(branches)), bool)
            if action_mask is not None:
                # Recover the per-branch choices from a factored Unity mask.
                for k, column in enumerate(self.game.choices.T):
                    offset = sum(branches[:k])
                    for choice in range(branches[k]):
                        blocked[:, offset + choice] = action_mask[
                            :, column == choice
                        ].all(1)
        output = np.vstack(
            [
                self._batch(
                    x[i : i + 8], None if blocked is None else blocked[i : i + 8]
                )
                for i in range(0, len(x), 8)
            ]
        )
        if self.game.continuous:
            expected = self.reference.act(x)
            self.max_error = max(
                self.max_error, float(np.max(np.abs(output - expected)))
            )
            np.testing.assert_allclose(output, expected, atol=1e-5, rtol=0)
        else:
            output = np.ravel_multi_index(output.T, branches)
            np.testing.assert_array_equal(
                output, self.reference.act(x, action_mask=action_mask)
            )
        self.checked += len(x)
        return output


def verify(args):
    with tempfile.TemporaryDirectory() as scratch:
        root = Path(scratch)
        with pa.from_unity(
            args.player,
            scene=scene_path(args.scene),
            seed=args.seed,
            shared=args.shared,
            time_scale=50,
            log=root / "player.log",
        ) as game:
            model = pa.load(args.actor, game)
            kit = root / "game.zip"
            pa.export_csharp(model, game, kit)
            with zipfile.ZipFile(kit) as archive:
                for item in ("PortableActor.cs", "policy.bytes"):
                    archive.extract(item, root)
            subprocess.run(
                [
                    "dotnet",
                    "build",
                    str(HOST),
                    "-c",
                    "Release",
                    f"-p:ActorSource={root / 'PortableActor.cs'}",
                ],
                check=True,
                stdout=subprocess.DEVNULL,
                timeout=120,
            )
            dll = HOST / "bin/Release/net10.0/PolicyHost.dll"
            with Portable(dll, root / "policy.bytes", game, model) as compiled:
                results = evaluate(game, args.steps, compiled)
                return {
                    "scene": args.scene,
                    "seed": args.seed,
                    "csharp_decisions": compiled.checked,
                    "max_action_error": compiled.max_error,
                    "evaluation": results,
                }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("player")
    parser.add_argument("actor", type=Path)
    parser.add_argument("--scene")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--seed", type=int, default=1700)
    parser.add_argument("--steps", type=int, default=256)
    print(json.dumps(verify(parser.parse_args()), indent=2))
