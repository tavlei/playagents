"""Compile the exported source and check the same weights through a .NET host."""

import json
import shutil
import struct
import subprocess
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch

import playagents as pa
from playagents.ppo import Policy, SplitPolicy
from playagents.sac import Actor


@pytest.fixture(scope="module")
def compiled(tmp_path_factory):
    if not shutil.which("dotnet") or not any(
        row.startswith("10.")
        for row in subprocess.check_output(
            ["dotnet", "--list-sdks"], text=True
        ).splitlines()
    ):
        pytest.skip("Install .NET 10 to compile the portable actor")
    folder = tmp_path_factory.mktemp("policy host")
    kit = folder / "driver.zip"
    pa.export_csharp(Actor(7, 2), pa.make("racing"), kit)
    with zipfile.ZipFile(kit) as archive:
        archive.extract("PortableActor.cs", folder)
    example = Path(__file__).resolve().parents[1] / "examples/PolicyHost"
    for name in ["Program.cs", "PolicyHost.csproj"]:
        shutil.copyfile(example / name, folder / name)
    subprocess.run(
        [
            "dotnet",
            "build",
            str(folder),
            "-c",
            "Release",
            f"-p:ActorSource={folder / 'PortableActor.cs'}",
        ],
        check=True,
        timeout=120,
    )
    assert (folder / "bin/Release/netstandard2.1/PolicyHost.dll").exists()
    return folder / "bin/Release/net10.0/PolicyHost.dll"


def exchange(compiled, path, observations, blocked=None, *, success=True):
    request = bytearray(struct.pack("<i", len(observations)))
    for i, x in enumerate(observations):
        request.extend(x.astype("<f4").tobytes())
        if blocked is not None:
            request.extend(blocked[i].astype("?").tobytes())
    request.extend(struct.pack("<i", 0))
    proc = subprocess.run(
        ["dotnet", str(compiled), str(path)],
        input=request,
        check=False,
        capture_output=True,
        timeout=15,
    )
    assert proc.returncode == (0 if success else 2), proc.stderr
    return proc.stdout


def test_portable_package_and_validation(tmp_path):
    game = pa.make("catch")
    model = Policy(game.features, game.actions)
    output = tmp_path / "kit.zip"
    pa.export_csharp(model, game, output)
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {
            "PortableActor.cs",
            "policy.bytes",
            "policy.json",
            "README.md",
            "LICENSE",
        }
        assert b"Apache License" in archive.read("LICENSE")
        desc = json.loads(archive.read("policy.json"))
        assert desc["branches"] == [3] and desc["output"] == "logits"
        expected = model(torch.tensor(desc["test"]["input"]))[0].detach().numpy()
        np.testing.assert_allclose(expected, desc["test"]["output"], atol=1e-6)
    before = output.read_bytes()
    for wrong in (
        pa.make("racing"),
        pa.make("pursuit"),
        SimpleNamespace(features=3, actions=2),
    ):
        with pytest.raises(ValueError):
            pa.export_csharp(model, wrong, output)
    assert output.read_bytes() == before


@pytest.mark.parametrize("kind", [Policy, SplitPolicy])
def test_multibranch_masks(compiled, kind, tmp_path):
    torch.manual_seed(23)
    rng = np.random.default_rng(7)
    game = SimpleNamespace(features=17, actions=12, branches=(2, 3, 2))
    actor = kind(17, 12)
    kit = tmp_path / "branches.zip"
    pa.export_csharp(actor, game, kit)
    with zipfile.ZipFile(kit) as archive:
        weights = archive.extract("policy.bytes", tmp_path)
    x = rng.normal(size=(128, 17)).astype(np.float32)
    blocked = rng.random((128, 7)) < 0.4
    blocked[:, [0, 3, 5]] = False
    choices = np.array(np.unravel_index(np.arange(12), game.branches)).T
    joint = np.column_stack(
        [blocked[:, a] | blocked[:, 2 + b] | blocked[:, 5 + c] for a, b, c in choices]
    )
    expected = choices[actor.act(x, action_mask=joint)]
    actual = np.frombuffer(
        exchange(compiled, weights, x, blocked), dtype="<i4"
    ).reshape(-1, 3)
    np.testing.assert_array_equal(actual, expected)
    exchange(compiled, weights, x[:1], np.ones((1, 7), bool), success=False)


def test_continuous_parity_and_corrupt_files(compiled, tmp_path):
    torch.manual_seed(15)
    game = pa.make("racing", 128)
    model = Actor(game.features, game.actions)
    kit = tmp_path / "driver.zip"
    pa.export_csharp(model, game, kit)
    with zipfile.ZipFile(kit) as archive:
        data = archive.read("policy.bytes")
    path = tmp_path / "policy.bytes"
    path.write_bytes(data)
    x = game.observe()
    y = np.frombuffer(exchange(compiled, path, x), dtype="<f4").reshape(-1, 2)
    np.testing.assert_allclose(y, model.act(x), rtol=0, atol=1e-5)
    exchange(compiled, path, np.full((1, 7), np.nan), success=False)
    for broken in [
        data[:10],
        data[:-2],
        data + b"x",
        data[:8] + struct.pack("<i", 3) + data[12:],
        data[:-4] + struct.pack("<f", float("inf")),
    ]:
        path.write_bytes(broken)
        exchange(compiled, path, x[:1], success=False)
