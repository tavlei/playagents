"""Batched Catch environment backed by the sample's C# rules."""

import subprocess
from pathlib import Path

import numpy as np


class CSharpCatch:
    features, actions = 3, 3

    def __init__(self, dll: Path, size: int = 128, seed: int = 0):
        if size < 1 or not 0 <= seed < 2**31:
            raise ValueError("expected positive size and nonnegative Int32 seed")
        self.size = size
        self._host = subprocess.Popen(
            ["dotnet", str(dll.resolve(strict=True)), str(size), str(seed)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
        )
        self._ready = False

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def close(self):
        try:
            self._host.stdin.close()
            self._host.wait(timeout=3)
        except (BrokenPipeError, subprocess.TimeoutExpired):
            self._host.kill()
            self._host.wait()
        finally:
            self._host.stdout.close()

    def _exchange(self, message):
        self._host.stdin.write(message)
        self._host.stdin.flush()
        length = self.size * 4 * 4
        packet = self._host.stdout.read(length)
        if len(packet) != length:
            raise RuntimeError("CatchHost stopped before returning the entire batch")
        rows = np.frombuffer(packet, dtype="<f4").reshape(self.size, 4)
        return rows[:, :3].copy(), rows[:, 3].copy()

    def reset(self, *, exhaustive=False):
        if exhaustive and self.size != 81:
            raise ValueError("exhaustive evaluation needs 81 lanes")
        obs, _ = self._exchange(b"E" if exhaustive else b"R")
        self._ready = True
        return obs

    def step(self, actions):
        if not self._ready:
            raise RuntimeError("call reset before step")
        if (
            actions.shape != (self.size,)
            or actions.dtype.kind not in "iu"
            or actions.min() < 0
            or actions.max() >= self.actions
        ):
            raise ValueError("expected one integer in [0, 2] per lane")
        obs, rewards = self._exchange(
            b"S" + actions.astype(np.uint8, copy=False).tobytes()
        )
        # Only the final Catch transition has nonzero reward (+1 or -1).
        return obs, rewards, rewards != 0
