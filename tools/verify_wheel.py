"""Build once and exercise the installed wheel outside the source checkout."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import threading
from importlib.resources import files
from pathlib import Path
from urllib.request import ProxyHandler, build_opener


def check(condition, message):
    if not condition:
        raise RuntimeError(message)


def exercise():
    import numpy as np
    import onnxruntime as ort

    import playagents as pa
    from playagents.studio import Studio, server
    from playagents.unity_transport import command

    installed = Path(pa.__file__).resolve()
    check(
        installed.is_relative_to(Path(sys.prefix).resolve()),
        f"Unexpected package path {installed}",
    )
    for name in (
        "studio.html",
        "studio.js",
        "studio.css",
        "viewer.js",
        "drive.js",
        "duel.js",
        "sample.json",
        "playground.html",
        "racing.rs",
        "unity_schema.pb",
        "PortableActor.cs",
        "NOTICE.txt",
    ):
        check((files("playagents") / name).is_file(), f"Missing wheel resource {name}")
    check(command().header.status == 200, "Unity message descriptor could not load")
    cli = Path(sys.executable).parent / (
        "playagents.exe" if os.name == "nt" else "playagents"
    )

    def run(*args):
        output = subprocess.check_output([str(cli), *args], text=True, timeout=120)
        return json.loads(output)

    run(
        "train",
        "--game",
        "racing",
        "--envs",
        "32",
        "--updates",
        "2",
        "--checkpoint",
        "driver.ckpt",
    )
    continued = run("resume", "driver.ckpt", "--updates", "2", "--save", "driver.pt")
    summary = run("export", "driver.pt", "driver.onnx", "--game", "racing")
    check(
        continued["mean_laps"] == summary["mean_laps"],
        "Saved actor did not reproduce evaluation",
    )
    run("export", "driver.pt", "driver.zip", "--game", "racing")
    check(Path("driver.zip").stat().st_size > 0, "Missing C# kit")
    env = pa.make("racing", 1)
    state = env.reset()
    expected = pa.load("driver.pt", env).act(state)
    session = ort.InferenceSession("driver.onnx", providers=["CPUExecutionProvider"])
    actual = session.run(None, {"observations": state})[0]
    np.testing.assert_allclose(actual, expected, atol=1.0e-5)
    gym = run("gym", "CartPole-v1", "--envs", "2", "--check-only")
    check(gym["check"]["transitions"] == 64, "Gymnasium bridge failed")
    with server(Studio("runs"), 0) as http:
        worker = threading.Thread(target=http.serve_forever)
        worker.start()
        try:
            root = f"http://127.0.0.1:{http.server_port}"
            opener = build_opener(ProxyHandler({}))
            with opener.open(root, timeout=10) as page:
                html = page.read()
                check(
                    b"Race the agent" in html and b"__DUEL__" not in html,
                    "Studio assets failed to load",
                )
            with opener.open(root + "/runs", timeout=10) as page:
                check(json.load(page)[0]["id"] == "sample", "Missing built-in example")
        finally:
            http.shutdown()
            worker.join()
    print(
        f"Installed wheel passed on {sys.platform} with Python {sys.version.split()[0]}",
        flush=True,
    )


def verify(wheel):
    source = Path(__file__).resolve()
    root = source.parents[1]
    with tempfile.TemporaryDirectory(prefix="playagents wheel ") as folder:
        base = Path(folder)
        runtime = base / "runtime"
        env = os.environ.copy()
        for name in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME"):
            env.pop(name, None)
        env["UV_PROJECT_ENVIRONMENT"] = str(runtime)

        def run(*args, cwd=root):
            subprocess.run(args, cwd=cwd, check=True, env=env, timeout=300)

        if wheel is None:
            run("uv", "build", "--wheel", "--out-dir", base)
            (wheel,) = base.glob("*.whl")
        else:
            wheel = wheel.resolve(strict=True)
        python = runtime / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        run(
            "uv",
            "sync",
            "--locked",
            "--no-dev",
            "--all-extras",
            "--no-install-project",
            "--python",
            f"{sys.version_info.major}.{sys.version_info.minor}",
        )
        run(
            "uv",
            "pip",
            "install",
            "--python",
            python,
            "--no-deps",
            "--offline",
            wheel,
            cwd=base,
        )
        run("uv", "pip", "check", "--python", python, cwd=base)
        run(python, "-I", source, "--installed", cwd=base)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wheel", type=Path)
    parser.add_argument("--installed", action="store_true", help=argparse.SUPPRESS)
    options = parser.parse_args()
    if options.installed:
        exercise()
    else:
        verify(options.wheel)
