"""Export discrete and continuous actors without the training-only value head."""

import numpy as np

from .checkpoints import atomic_file


def layers(model, actions):
    if getattr(model, "continuous", False):
        expected = 2 * actions
    elif hasattr(model, "value"):
        expected = actions
    else:
        expected = actions + 1
    if model.net[4].out_features != expected:
        raise ValueError("actor output dimensions do not match game actions")
    for i in (0, 2, 4):
        layer = model.net[i]
        weight = layer.weight.detach().cpu().numpy()
        bias = layer.bias.detach().cpu().numpy()
        if i == 4:
            weight, bias = weight[:actions], bias[:actions]
        if not np.isfinite(weight).all() or not np.isfinite(bias).all():
            raise ValueError("non-finite policy parameters")
        yield weight, bias


def export_onnx(model, game, path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    continuous = getattr(model, "continuous", False)
    if (
        continuous != bool(getattr(game, "continuous", False))
        or model.net[0].in_features != game.features
    ):
        raise ValueError("actor and game schemas are incompatible")
    output = "actions" if continuous else "logits"
    nodes = []
    parameters = []
    previous = "observations"
    for index, (weight, bias) in enumerate(layers(model, game.actions)):
        w, b, out = f"w{index}", f"b{index}", f"hidden{index}"
        parameters.extend(
            [
                numpy_helper.from_array(weight.T.copy(), w),
                numpy_helper.from_array(bias, b),
            ]
        )
        terminal = index == 2
        nodes.append(
            helper.make_node(
                "Gemm",
                [previous, w, b],
                ["logits" if terminal and not continuous else out],
            )
        )
        if not terminal:
            previous = f"activation{index}"
            nodes.append(helper.make_node("Tanh", [out], [previous]))
    if continuous:
        nodes.append(helper.make_node("Tanh", [out], [output]))
    graph = helper.make_graph(
        nodes,
        "PlayAgents",
        [
            helper.make_tensor_value_info(
                "observations", TensorProto.FLOAT, [1, game.features]
            )
        ],
        [helper.make_tensor_value_info(output, TensorProto.FLOAT, [1, game.actions])],
        parameters,
    )
    actor = helper.make_model(
        graph,
        producer_name="playagents",
        ir_version=8,
        opset_imports=[helper.make_opsetid("", 13)],
    )
    onnx.checker.check_model(actor, full_check=True)
    with atomic_file(path) as out:
        out.write(actor.SerializeToString())
