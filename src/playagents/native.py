"""Build the optional CPU kernel only when explicitly requested."""

import ctypes
import functools
import subprocess
import tempfile
from pathlib import Path

import numpy as np


@functools.lru_cache(maxsize=1)
def kernel():
    source = Path(__file__).with_name("racing.rs")
    folder = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    lib = Path(folder.name) / "racing.dll"
    try:
        subprocess.run(
            [
                "rustc",
                "--edition=2021",
                "--crate-type=cdylib",
                "-O",
                str(source),
                "-o",
                str(lib),
            ],
            check=True,
        )
    except (FileNotFoundError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            "Rust backend requires rustc on PATH and a working linker"
        ) from exc
    advance = ctypes.CDLL(str(lib)).advance
    advance.restype = None
    advance.argtypes = [ctypes.c_size_t, *([ctypes.c_void_p] * 6), ctypes.c_float]

    def run(state, controls, track, tick):
        n = len(state)
        for arr, columns in ((state, 4), (controls, 2), (track, 128)):
            if (
                arr.shape != (n, columns)
                or arr.dtype != np.float64
                or not arr.flags.c_contiguous
                or not arr.flags.aligned
            ):
                raise ValueError("invalid native array")
        if (
            not state.flags.writeable
            or np.shares_memory(state, controls)
            or np.shares_memory(state, track)
        ):
            raise ValueError("expected independent writable state")
        rewards = np.empty(n, np.float32)
        off = np.empty(n, np.bool_)
        obs = np.empty((n, 7), np.float32)
        advance(
            n,
            *(x.ctypes.data for x in (state, controls, track, rewards, off, obs)),
            1 - tick / 128,
        )
        return obs, rewards, off

    run.folder = folder
    return run
