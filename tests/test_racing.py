import shutil

import numpy as np
import pytest
import torch

import playagents as pa
from playagents.sac import Actor


@pytest.mark.skipif(not shutil.which("rustc"), reason="optional Rust compiler")
def test_native_parity():
    python = pa.make("racing", 16, seed=23)
    rust = pa.make("racing", 16, seed=23, backend="rust")
    rng = np.random.default_rng(77)
    for t in range(384):
        actions = rng.uniform(-1, 1, (16, 2))
        result = python.step(actions)
        for x, y in zip(result, rust.step(actions)):
            np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(python.state, rust.state)
        np.testing.assert_array_equal(python.offroad, rust.offroad)
        assert result[2].all() == ((t + 1) % 128 == 0)


def test_racing_validation():
    env = pa.make("Racing-v1", 1)
    for values in ([[np.nan, 0]], [[1.1, 0]], [[np.inf, 0]], [[0]]):
        with pytest.raises(ValueError):
            env.step(values)
    assert env.tick == 0
    with pytest.raises(ValueError):
        pa.train(env, "ppo")
    with pytest.raises(ValueError):
        pa.train(pa.make("catch"), "sac")


def test_sac_converges_and_loads(tmp_path):
    env = pa.make("racing", 64)
    model = pa.train(env, updates=16)
    result = pa.evaluate(model, "racing")
    assert result["mean_laps"] > 1.35 and result["offroad_rate"] < 0.1
    path = tmp_path / "actor.pt"
    pa.save(model, path)
    assert result == pa.evaluate(pa.load(path, "racing"), "racing")
    with pytest.raises(ValueError):
        pa.load(path, "catch")


def test_onnx_continuous(tmp_path):
    pytest.importorskip("onnx")
    import onnxruntime as ort

    model = Actor(7, 2)
    env = pa.make("racing", 16)
    obs = env.reset()
    path = tmp_path / "racing.onnx"
    pa.export_onnx(model, env, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    result = np.concatenate(
        [session.run(["actions"], {"observations": x[None]})[0] for x in obs]
    )
    np.testing.assert_allclose(result, model.act(obs), atol=1e-5)
    actions, logp = model.sample(torch.as_tensor(obs))
    assert torch.isfinite(logp).all() and (actions.abs() <= 1).all()
