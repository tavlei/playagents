"""Train PPO in Unity's prebuilt Basic scene. See unity/README.md."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

from playagents.basic import Basic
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("player")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--updates", type=int, default=20)
    parser.add_argument("--save", type=Path)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--api-wheel", type=Path, required=True)
    args = parser.parse_args()
    digest = hashlib.sha256(args.api_wheel.read_bytes()).hexdigest()
    if digest != "fbb7e54c6327a53f0b7dd615de49414af496e5f766ccc10f175d3731b32bb985":
        parser.error("expected the official mlagents-envs 1.1.0 wheel")
    sys.path.insert(0, str(args.api_wheel.resolve()))
    from mlagents_envs.environment import ActionTuple, UnityEnvironment
    from mlagents_envs.side_channel.engine_configuration_channel import (
        EngineConfigurationChannel,
    )

    torch.set_num_threads(1)
    channel = EngineConfigurationChannel()
    channel.set_configuration_parameters(time_scale=50)
    env = UnityEnvironment(
        args.player,
        seed=args.seed,
        no_graphics=True,
        timeout_wait=30,
        additional_args=[
            "--mlagents-scene-name",
            "Assets/ML-Agents/Examples/Basic/Scenes/Basic.unity",
        ],
        side_channels=[channel],
    )
    try:
        game = Basic(env, ActionTuple)
        rng = np.random.default_rng(args.seed)
        baseline = evaluate(game, lambda _: rng.integers(3, size=1))
        before = game.episodes
        phases = {}
        model = train(
            game, seed=args.seed, updates=args.updates, steps=64, timings=phases
        )
        completed = game.episodes - before
        result = evaluate(game, model.act)
        if args.save:
            torch.save(model.state_dict(), args.save)
        report = json.dumps(
            {
                "seed": args.seed,
                "behavior": game.name,
                "training_steps": args.updates * 64,
                "training_episodes": completed,
                "loop_seconds": phases,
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
