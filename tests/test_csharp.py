import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from playagents.csharp import CSharpCatch
from playagents.game import Catch


@pytest.fixture(scope="module")
def host():
    if not shutil.which("dotnet") or not any(
        line.startswith("10.")
        for line in subprocess.check_output(
            ["dotnet", "--list-sdks"], text=True
        ).splitlines()
    ):
        pytest.skip("C# sample requires the .NET 10 SDK")
    project = Path(__file__).resolve().parents[1] / "examples" / "CatchHost"
    subprocess.run(
        ["dotnet", "build", str(project), "-c", "Release"], check=True, timeout=90
    )
    return project / "bin" / "Release" / "net10.0" / "CatchHost.dll"


def test_cross_language_steps(host):
    reference = Catch(81)
    rng = np.random.default_rng(91)
    with CSharpCatch(host, 81) as game:
        for action in (0, 1, 2, None):
            obs = game.reset(exhaustive=True)
            reference.reset()
            reference.player, reference.target = np.indices((9, 9)).reshape(2, -1)
            np.testing.assert_array_equal(obs, reference.observe())
            for tick in range(8):
                actions = (
                    np.full(81, action)
                    if action is not None
                    else rng.integers(3, size=81)
                )
                obs, r, d = game.step(actions)
                x, reward, done = reference.step(actions)
                np.testing.assert_array_equal(r, reward)
                np.testing.assert_array_equal(d, done)
                if tick < 7:
                    np.testing.assert_array_equal(obs, x)
                else:
                    # The two hosts use different random generators for auto-reset.
                    assert (obs[:, 2] == 1).all()
                    assert obs.dtype == r.dtype == np.float32
                    assert d.dtype == np.bool_


def test_invalid_actions_and_seeded_reset(host):
    with CSharpCatch(host, 3) as a, CSharpCatch(host, 3) as b:
        with pytest.raises(RuntimeError, match="reset"):
            a.step(np.ones(3, int))
        with pytest.raises(ValueError, match="81"):
            a.reset(exhaustive=True)
        np.testing.assert_array_equal(a.reset(), b.reset())
        for invalid in ([0, 1], [0, 1, 256], [-1, 0, 1], [0, 1, 0.5]):
            with pytest.raises(ValueError, match="integer"):
                a.step(np.array(invalid))
        for _ in range(19):
            actions = np.arange(3)
            for left, right in zip(a.step(actions), b.step(actions)):
                np.testing.assert_array_equal(left, right)
