"""Build a local test archive with pinned dependencies and freshly trained examples."""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import tomllib
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "tools" / "candidate"


def run(*args, cwd=ROOT, runtime=None):
    env = os.environ.copy()
    for name in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV", "UV_PROJECT_ENVIRONMENT"):
        env.pop(name, None)
    if runtime is not None:
        env["UV_PROJECT_ENVIRONMENT"] = str(runtime)
    subprocess.run(args, cwd=cwd, env=env, check=True, timeout=600)


def project(folder, settings):
    pins = (
        subprocess.check_output(
            [
                "uv",
                "export",
                "--locked",
                "--all-extras",
                "--no-dev",
                "--no-emit-project",
                "--no-header",
                "--no-annotate",
                "--no-hashes",
            ],
            cwd=ROOT,
            text=True,
        )
        .strip()
        .splitlines()
    )
    (wheel,) = folder.glob("*.whl")
    extras = ",".join(sorted(settings["project"]["optional-dependencies"]))
    dependencies = [
        f"playagents[{extras}]",
        *[line for line in pins if line and not line.startswith("#")],
    ]
    manifest = f"""[project]
name = "playagents-local"
version = "0"
requires-python = ">=3.12,<3.13"
dependencies = {json.dumps(dependencies, indent=4)}

[tool.uv.sources]
playagents = {{ path = "{wheel.name}" }}
torch = [{{ index = "pytorch-cpu", marker = "sys_platform != 'darwin'" }}]

[[tool.uv.index]]
name = "pytorch-cpu"
url = "https://download.pytorch.org/whl/cpu"
explicit = true
"""
    (folder / "pyproject.toml").write_text(manifest, encoding="utf8")
    run("uv", "lock", "--quiet", cwd=folder)


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def archive(folder):
    checksum = folder / "SHA256SUMS"
    paths = sorted(p for p in folder.rglob("*") if p.is_file())
    checksum.write_text(
        "".join(f"{digest(p)}  {p.relative_to(folder).as_posix()}\n" for p in paths),
        encoding="utf8",
    )
    target = folder.parent / (folder.name + ".zip")
    with zipfile.ZipFile(target, "x", zipfile.ZIP_DEFLATED, compresslevel=7) as out:
        for path in sorted([*paths, checksum], key=lambda p: p.stat().st_mtime_ns):
            if path.is_symlink() or ".venv" in path.relative_to(folder).parts:
                raise ValueError("Unexpected symlink or virtual environment in archive")
            out.write(path, path.relative_to(folder.parent).as_posix())
    with zipfile.ZipFile(target) as check:
        bad = check.testzip()
        if bad is not None:
            raise RuntimeError(f"Corrupt zip member {bad}")
    return target


def build(destination):
    config = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf8"))
    version = config["project"]["version"]
    name = f"PlayAgents-{version}"
    destination = destination.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    for suffix in ("", ".zip", ".zip.sha256"):
        if (destination / (name + suffix)).exists():
            raise FileExistsError(
                f"{name} already exists. Choose another --out directory."
            )
    with tempfile.TemporaryDirectory(dir=destination) as scratch:
        folder = Path(scratch) / name
        folder.mkdir()
        run("uv", "build", "--out-dir", folder)
        project(folder, config)
        for item in ("Start.command", "Start.cmd", "TEST.md", "TEST-RU.md"):
            shutil.copyfile(SCRIPTS / item, folder / item)
        (folder / "Start.command").chmod(0o755)
        shutil.copyfile(ROOT / "LICENSE", folder / "LICENSE")
        shutil.copyfile(ROOT / "src/playagents/NOTICE.txt", folder / "NOTICE.txt")
        shutil.copytree(ROOT / "benchmarks", folder / "benchmarks")
        run(
            "uv",
            "run",
            "--locked",
            "--no-dev",
            "--python",
            "3.12",
            "python",
            "-I",
            ROOT / "tools/seed_candidate.py",
            cwd=folder,
            runtime=Path(scratch) / "venv",
        )
        report = json.loads((folder / "verification.json").read_text(encoding="utf8"))
        if report["versions"]["playagents"] != version:
            raise RuntimeError("Installed the wrong candidate version")
        zipped = archive(folder)
        output = destination / zipped.name
        checksum = f"{digest(zipped)}  {zipped.name}\n"
        folder.rename(destination / name)
        zipped.rename(output)
        (destination / (output.name + ".sha256")).write_text(checksum, encoding="utf8")
        print(checksum.strip())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "dist")
    build(parser.parse_args().out)
