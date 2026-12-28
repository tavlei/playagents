"""Opt-in snapshot selection on a separate validation game."""

from copy import deepcopy
from math import isfinite
from time import perf_counter

from .validation import evaluate_game


class PolicySelector:
    """Use as a callback. Keep the first actor with the highest validation return."""

    def __init__(self, game, every, *, episodes_per_lane=1, max_steps=10000):
        if type(every) is not int or every < 1:
            raise ValueError("every must be a positive number of 32-tick blocks")
        self.game = game
        self.every = every
        self.episodes_per_lane = episodes_per_lane
        self.max_steps = max_steps
        self.history = []
        self.best = None
        self.model = None
        self.seconds = 0.0

    def __call__(self, tick, model):
        if tick % (32 * self.every) == 0:
            self._score(tick, model)

    def finish(self, tick, model):
        """Include a final off-interval actor and return a separate evaluation copy."""
        if not self.history or self.history[-1]["tick"] != tick:
            self._score(tick, model)
        return self.model

    def _score(self, tick, model):
        start = perf_counter()
        if self.history and tick <= self.history[-1]["tick"]:
            raise ValueError("provide increasing tick counts for one training run")
        candidate = deepcopy(model).eval()
        result = evaluate_game(
            candidate, self.game, self.episodes_per_lane, self.max_steps
        )
        if not isfinite(result["mean_return"]):
            raise ValueError("non-finite validation score")
        item = {"tick": tick, **result}
        self.history.append(item)
        if self.best is None or item["mean_return"] > self.best["mean_return"]:
            self.best = item
            self.model = candidate
        self.seconds += perf_counter() - start
