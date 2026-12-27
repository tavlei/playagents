import numpy as np
import pytest
import torch

from playagents.export import export_onnx
from playagents.game import Catch
from playagents.ppo import Policy, SplitPolicy
from playagents.pursuit import Pursuit


@pytest.mark.parametrize("policy", [Policy, SplitPolicy])
@pytest.mark.parametrize("game", [Catch, Pursuit])
def test_actor_parity(tmp_path, policy, game):
    pytest.importorskip("onnx")
    import onnxruntime as ort

    torch.manual_seed(17)
    model = policy(game.features, game.actions)
    file = tmp_path / "test.onnx"
    export_onnx(model, game, file)
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(
        str(file), options, providers=["CPUExecutionProvider"]
    )
    obs = game(64, 78).observe()
    expected = model(torch.from_numpy(obs))[0].detach().numpy()
    actual = np.concatenate(
        [session.run(["logits"], {"observations": row[None, :]})[0] for row in obs]
    )
    np.testing.assert_allclose(actual, expected, atol=1e-5)
    np.testing.assert_array_equal(actual.argmax(1), model.act(obs))
