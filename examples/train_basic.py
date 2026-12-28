"""Train PPO in Unity's prebuilt Basic scene. See unity/README.md."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from playagents.basic import Basic
from playagents.export import export_onnx
from playagents.ppo import train


def evaluate(game, policy, episodes=10):
    obs = game.reset()
    returns = []
    total = 0.0
    for _ in range(episodes * 200):
        obs, reward, done = game.step(policy(obs))
        total += float(reward[0])
        if done[0]:
            returns.append(total)
            total = 0.0
            if len(returns) == episodes:
                break
    return {
        "episodes": len(returns),
        "mean_return": float(np.mean(returns)) if returns else None,
        "positive": sum(r > 0 for r in returns),
    }


def replay(game, model, output):
    import onnxruntime as ort

    export_onnx(model, Basic, output)
    session = ort.InferenceSession(str(output), providers=["CPUExecutionProvider"])
    matched = 0

    def act(obs):
        nonlocal matched
        logits = session.run(["logits"], {"observations": obs})[0]
        action = logits.argmax(axis=1)
        np.testing.assert_array_equal(action, model.act(obs))
        matched += 1
        return action

    result = evaluate(game, act)
    if result["episodes"] != 10:
        raise RuntimeError("ONNX policy did not finish ten episodes")
    return {**result, "matched_actions": matched}


def open_player(args, scene):
    digest = hashlib.sha256(args.api_wheel.read_bytes()).hexdigest()
    if digest != "fbb7e54c6327a53f0b7dd615de49414af496e5f766ccc10f175d3731b32bb985":
        raise ValueError("expected the official mlagents-envs 1.1.0 wheel")
    sys.path.insert(0, str(args.api_wheel.resolve()))
    from concurrent.futures import ThreadPoolExecutor

    import grpc
    from mlagents_envs import rpc_communicator as rpc
    from mlagents_envs.environment import ActionTuple, UnityEnvironment
    from mlagents_envs.side_channel.engine_configuration_channel import (
        EngineConfigurationChannel,
    )

    # The reference client normally binds to all interfaces. Keep legacy
    # comparison runs local, with exactly one player on this port.
    class LocalRpc(rpc.RpcCommunicator):
        def create_server(self):
            self.pool = ThreadPoolExecutor(max_workers=1)
            self.server = grpc.server(self.pool, options=(("grpc.so_reuseport", 0),))
            self.unity_to_external = rpc.UnityToExternalServicerImplementation()
            rpc.add_UnityToExternalProtoServicer_to_server(
                self.unity_to_external, self.server
            )
            self.server.add_insecure_port(f"127.0.0.1:{self.port}")
            self.server.start()
            self.is_open = True

        def close(self):
            super().close()
            self.pool.shutdown(wait=True)

    class LocalPlayer(UnityEnvironment):
        _get_communicator = staticmethod(LocalRpc)

    torch.set_num_threads(1)
    channel = EngineConfigurationChannel()
    channel.set_configuration_parameters(time_scale=50)
    env = LocalPlayer(
        args.player,
        seed=args.seed,
        no_graphics=True,
        timeout_wait=30,
        additional_args=[
            "--mlagents-scene-name",
            f"Assets/ML-Agents/Examples/{scene}/Scenes/{scene}.unity",
        ],
        side_channels=[channel],
    )
    return env, ActionTuple


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("player")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument(
        "--restarts",
        type=int,
        default=1,
        help="Number of independent PPO initializations including the first",
    )
    parser.add_argument(
        "--onnx", type=Path, help="Export and replay the actor in the Unity player"
    )
    parser.add_argument("--save", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--api-wheel", type=Path, required=True)
    args = parser.parse_args()
    if args.restarts < 1 or args.updates < 1:
        parser.error("restarts and updates must be positive")
    paths = [
        p.resolve() for p in (args.onnx, args.save, args.report, args.api_wheel) if p
    ]
    if len(paths) != len(set(paths)) or (args.onnx and args.onnx.suffix != ".onnx"):
        parser.error("choose distinct files and an .onnx model path")
    env, ActionTuple = open_player(args, "Basic")
    from mlagents_envs.timers import get_timer_root

    def exchange_clock():
        step = get_timer_root().children.get("UnityEnvironment.step")
        if step is None:
            return 0.0
        return step.children["communicator.exchange"].total

    try:
        game = Basic(env, ActionTuple, exchange_clock=exchange_clock)
        rng = np.random.default_rng(args.seed)
        baseline = evaluate(game, lambda _: rng.integers(3, size=1))
        trials = []
        best_return = -float("inf")
        for seed in range(args.seed, args.seed + args.restarts):
            before = game.episodes
            phases = {}
            candidate = train(
                game, seed=seed, updates=args.updates, steps=64, timings=phases
            )
            completed = game.episodes - before
            exchanges = game.exchanges
            validation = evaluate(game, candidate.act)
            trials.append(
                {
                    "seed": seed,
                    "training_episodes": completed,
                    "loop_seconds": phases,
                    "validation": validation,
                    "unity_exchanges": exchanges,
                }
            )
            if validation["episodes"] == 10 and validation["mean_return"] > best_return:
                model = candidate
                selected = seed
                best_return = validation["mean_return"]
        if best_return == -float("inf"):
            raise RuntimeError("No candidate finished ten validation episodes")
        result = evaluate(game, model.act)
        if args.save:
            torch.save(model.state_dict(), args.save)
        report = json.dumps(
            {
                "seed": args.seed,
                "selected_seed": selected,
                "trials": trials,
                "onnx": replay(game, model, args.onnx) if args.onnx else None,
                "behavior": game.name,
                "training_steps": args.updates * 64 * args.restarts,
                "training_episodes": sum(t["training_episodes"] for t in trials),
                "loop_seconds": {
                    key: sum(t["loop_seconds"][key] for t in trials) for key in phases
                },
                "random": baseline,
                "ppo": result,
            },
            indent=2,
        )
        if args.report:
            args.report.write_text(report + "\n", encoding="utf-8")
        print(report)
    finally:
        env.close()


if __name__ == "__main__":
    main()
