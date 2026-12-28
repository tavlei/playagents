"""Exercise a trusted local candidate on the current platform with a warm uv cache."""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import tempfile
import time
import tomllib
import zipfile
from contextlib import contextmanager
from pathlib import Path
from urllib.request import ProxyHandler, build_opener


def digest(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def extract(package, folder):
    expected = package.with_suffix(".zip.sha256").read_text(encoding="utf8").split()[0]
    if digest(package) != expected:
        raise ValueError("The archive checksum differs")
    with zipfile.ZipFile(package) as archive:
        archive.extractall(folder)
        mode = archive.getinfo(f"{package.stem}/Start.command").external_attr >> 16
        if os.name != "nt" and not mode & 0o111:
            raise ValueError("macOS launcher is missing its execute bit")
    root = folder / package.stem
    hashes = (root / "SHA256SUMS").read_text(encoding="utf8").splitlines()
    listed = {}
    for line in hashes:
        checksum, name = line.split("  ", 1)
        listed[name] = checksum
    actual = {
        file.relative_to(root).as_posix(): digest(file)
        for file in root.rglob("*")
        if file.is_file() and file.name != "SHA256SUMS"
    }
    if listed != actual:
        raise ValueError("The extracted file set or its checksums differ")
    print(f"Verified {len(listed)} files")
    return root


def arguments(root):
    if os.name == "nt":
        return ["cmd", "/d", "/c", "Start.cmd"]
    launcher = root / "Start.command"
    launcher.chmod(0o755)
    return [str(launcher)]


@contextmanager
def launch(root, env):
    options = (
        {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP}
        if os.name == "nt"
        else {"start_new_session": True}
    )
    proc = subprocess.Popen(
        arguments(root), cwd=root, env=env, stdin=subprocess.DEVNULL, **options
    )
    try:
        yield proc
    finally:
        if proc.poll() is None:
            if os.name == "nt":
                # Only the temporary launcher and its own test children.
                subprocess.run(
                    ["taskkill", "/PID", str(proc.pid), "/T", "/F"],
                    check=True,
                    timeout=15,
                )
            else:
                os.killpg(proc.pid, signal.SIGINT)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                if os.name != "nt":
                    os.killpg(proc.pid, signal.SIGTERM)
                proc.wait(timeout=10)
                raise


def ready(root, proc):
    deadline = time.monotonic() + 120
    marker = root / "opened.txt"
    while not marker.is_file() and time.monotonic() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"Launcher exited early with status {proc.returncode}")
        time.sleep(0.1)
    session = json.loads((root / "runs/.studio.json").read_text(encoding="utf8"))
    expected = f"http://127.0.0.1:{session['port']}/"
    if marker.read_text(encoding="utf8") != expected:
        raise RuntimeError("Unexpected browser address")
    marker.unlink()
    return expected


def verify(package):
    env = os.environ.copy()
    for name in ("VIRTUAL_ENV", "PYTHONPATH", "PYTHONHOME", "UV_PROJECT_ENVIRONMENT"):
        env.pop(name, None)
    env.update(BROWSER="python record_open.py %s", UV_OFFLINE="1", UV_NO_PROGRESS="1")
    with tempfile.TemporaryDirectory(prefix="PlayAgents test ") as tmp:
        root = extract(package, Path(tmp))
        # Intercept the browser launch locally so CI never touches a desktop.
        (root / "record_open.py").write_text(
            "import sys\nfrom pathlib import Path\n"
            "Path('url.tmp').write_text(sys.argv[-1],encoding='utf8')\n"
            "Path('url.tmp').replace('opened.txt')\n",
            encoding="utf8",
        )
        report = json.loads((root / "verification.json").read_text(encoding="utf8"))
        project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf8"))[
            "project"
        ]["name"]
        if project != "playagents-local":
            raise ValueError("Expected a local candidate project")
        opener = build_opener(ProxyHandler({}))
        with launch(root, env) as first:
            url = ready(root, first)
            version = subprocess.check_output(
                [
                    "uv",
                    "run",
                    "--locked",
                    "--no-dev",
                    "--python",
                    "3.12",
                    "python",
                    "-m",
                    "playagents",
                    "--version",
                ],
                cwd=root,
                env=env,
                text=True,
                timeout=30,
            ).strip()
            if version != "playagents " + report["versions"]["playagents"]:
                raise RuntimeError("Launcher used the wrong package version")
            with opener.open(url + "runs", timeout=10) as connection:
                ids = {run["id"] for run in json.load(connection)}
            if ids != {"sample", *(run["id"] for run in report["runs"].values())}:
                raise RuntimeError("The extracted run history is incomplete")
            with launch(root, env) as second:
                if second.wait(timeout=60) != 0 or ready(root, second) != url:
                    raise RuntimeError(
                        "Second launcher failed to reuse the live Studio"
                    )
            if first.poll() is not None:
                raise RuntimeError("The primary Studio stopped unexpectedly")
        with launch(root, env) as restarted:
            url = ready(root, restarted)
            with opener.open(url, timeout=10) as connection:
                if b"Race the agent" not in connection.read():
                    raise RuntimeError("Studio did not restart successfully")
        print("Launcher, directory lock and restart verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "package", type=Path, help="Trusted local zip adjacent to its .sha256 file"
    )
    package = parser.parse_args().package.resolve()
    if package.is_dir():
        (package,) = package.glob("PlayAgents-*.zip")
    verify(package)
