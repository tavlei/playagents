"""Train continuous SAC against a user-supplied ML-Agents 3DBall player."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from train_basic import open_player

from playagents.ball import Ball
from playagents.export import export_onnx
from playagents.sac import train


def evaluate(game, act):
    obs = game.reset()
    hits = 0
    total = 0.0
    for _ in range(256):
        obs, r, d = game.step(act(obs))
        hits += int((d & ~game.truncated).sum())
        total += float(r.mean())
    return {"falls": hits, "return_per_platform": total}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("player")
    parser.add_argument("--api-wheel", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--steps", type=int, default=4096)
    parser.add_argument("--report", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    env, actions = open_player(args, "3DBall")
    try:
        game = Ball(env, actions)
        rng = np.random.default_rng(args.seed)
        baseline = evaluate(game, lambda x: rng.uniform(-1, 1, (len(x), 2)))
        phases = {}
        model = train(
            game, steps=args.steps, seed=args.seed, timings=phases, alpha=0.04
        )
        score = evaluate(game, model.act)
        results = {
            "platforms": game.size,
            "training_steps": args.steps,
            "seed": args.seed,
            "random": baseline,
            "sac": score,
            "loop_seconds": phases,
        }
        if args.output:
            import onnxruntime as ort

            args.output.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.output / "ball.pt")
            file = args.output / "ball.onnx"
            export_onnx(model, Ball, file)
            session = ort.InferenceSession(
                str(file), providers=["CPUExecutionProvider"]
            )

            def act(obs):
                out = np.concatenate(
                    [
                        session.run(["actions"], {"observations": x[None]})[0]
                        for x in obs
                    ]
                )
                np.testing.assert_allclose(out, model.act(obs), atol=2e-5)
                return out

            results["onnx"] = evaluate(game, act)
        report = json.dumps(results, indent=2)
        print(report)
        if args.report:
            args.report.write_text(report + "\n", encoding="utf8")
    finally:
        env.close()


if __name__ == "__main__":
    main()
