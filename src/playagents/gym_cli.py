"""Gymnasium experiments for the console. Factories and custom masks use the API."""

from contextlib import ExitStack
from itertools import pairwise

import numpy as np

from . import api
from .gym import GymGame
from .selection import PolicySelector
from .validation import check_game


class RandomPolicy:
    def __init__(self, env, seed):
        self.rng = np.random.default_rng(seed)
        self.env = env

    def act(self, x):
        if self.env.continuous:
            return self.rng.uniform(-1, 1, (len(x), self.env.actions)).astype(
                np.float32
            )
        return self.rng.integers(self.env.actions, size=len(x))


def run(args):
    try:
        import gymnasium as gym
    except ImportError as exc:
        raise ValueError(
            "Run with uv run --extra gym playagents gym or install playagents[gym]."
        ) from exc
    selector = None
    if args.select_every:
        ranges = sorted(
            [
                (args.seed, args.envs),
                (args.validation_seed, 4),
                (args.eval_seed, args.eval_envs),
            ]
        )
        if any(lo + n > hi for (lo, n), (hi, _) in pairwise(ranges)):
            raise ValueError(
                "choose disjoint training, validation and evaluation lane seeds"
            )
    try:
        with ExitStack() as stack:
            env = stack.enter_context(GymGame(args.id, args.envs, args.seed))
            contract = check_game(env, steps=32)
            result = {
                "gymnasium": gym.__version__,
                "check": contract,
                "features": env.features,
                "actions": env.actions,
            }
            if args.check_only:
                return result
            phases = {}
            algo = args.algo or ("sac" if env.continuous else "ppo")
            if args.load:
                actor = api.load(args.load, env)
            else:
                if args.select_every:
                    validation = stack.enter_context(
                        GymGame(args.id, 4, args.validation_seed)
                    )
                    selector = PolicySelector(
                        validation, args.select_every, max_steps=args.max_steps
                    )
                actor = api.train(
                    env,
                    algo,
                    updates=args.updates,
                    seed=args.seed,
                    timings=phases,
                    callback=selector,
                )
                if selector is not None:
                    last = actor
                    actor = selector.finish(32 * args.updates, last)
                    result.update(
                        validation=selector.history,
                        selected_update=selector.best["tick"] // 32,
                        validation_seconds=selector.seconds,
                    )
                result.update(
                    algo=algo,
                    training_steps=args.envs * args.updates * 32,
                    loop_seconds=phases,
                )
                if args.save:
                    api.save(actor, args.save)
        with GymGame(args.id, args.eval_envs, args.eval_seed) as test:
            policies = [("random", RandomPolicy(test, 7)), ("actor", actor)]
            if selector is not None:
                policies.append(("last", last))
            for label, policy in policies:
                result[label] = api.evaluate(
                    policy,
                    test,
                    episodes_per_lane=args.episodes,
                    max_steps=args.episodes * args.max_steps,
                )
        return result
    except gym.error.Error as exc:
        raise ValueError(str(exc)) from exc
