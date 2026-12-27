"""Compare matched teams, then render three rounds of the first trained policy."""

import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from playagents.formation import Formation, evaluate
from playagents.ppo import train

COLORS = ("#67f1ce", "#9cb5ff")
FONT = ImageFont.load_default(size=20)


def frame(players, slots, paths, hits, tick):
    image = Image.new("RGB", (960, 384), "#090f1b")
    d = ImageDraw.Draw(image)
    for lane, label in enumerate(("Random pair", "PPO + random", "PPO pair")):
        left = 16 + 316 * lane

        def xy(p, x=left):
            return (x + 23 + int(p[0] * 250), 90 + int(p[1] * 250))

        active = bool(
            np.all(
                np.linalg.norm(players[lane] - slots[lane], axis=1) <= Formation.radius
            )
        )
        d.text((left, 22), label, font=FONT, fill="#ffffff")
        d.text(
            (left + 292, 22),
            f"{hits[lane]:02}/{tick:02}",
            font=FONT,
            anchor="rt",
            fill="#ffe28a",
        )
        d.rounded_rectangle(
            (left, 67, left + 296, 363),
            14,
            "#131f31",
            outline="#ffd864" if active else "#2b394c",
            width=2,
        )
        for x in range(11):
            for y in range(11):
                d.circle(xy([x / 10, y / 10]), 1, "#32485f")
        d.line([xy(p) for p in slots[lane]], "#ffd864" if active else "#536079", 2)
        center = xy(slots[lane].mean(axis=0))
        d.regular_polygon((*center, 9), 4, rotation=45, fill="#ffdc64")
        for i, color in enumerate(COLORS):
            d.circle(xy(slots[lane, i]), 250 * Formation.radius, outline=color, width=2)
            d.line([xy(p[lane, i]) for p in paths[-8:]], color, width=3)
            d.circle(xy(players[lane, i]), 7, fill=color, outline="#ffffff", width=1)
    return image


def replay(policy):
    game = Formation(3, seed=57)
    rng = np.random.default_rng(91)
    frames = []
    for _ in range(3):
        for array in (game.players, game.center, game.velocity, game.phi, game.slots):
            array[:] = array[0]
        paths = [game.players.copy()]
        hits = np.zeros(3, int)
        for tick in range(1, 33):
            actions = np.tile(rng.integers(9, size=2), 3)
            actions[[2, 4, 5]] = policy(game.observe()[[2, 4, 5]])
            # The last tick updates these arrays before replacing them on reset.
            players, slots = game.players, game.slots
            game.step(actions)
            hits += game.in_formation
            paths.append(players.copy())
            frames.append(frame(players, slots, paths, hits, tick))
    frames[0].save(
        Path(__file__).with_suffix(".gif"),
        save_all=True,
        append_images=frames[1:],
        duration=([100] * 31 + [600]) * 3,
        loop=0,
    )


def main():
    torch.set_num_threads(1)
    trials = []
    for seed in range(3):
        timings = {}
        model = train(Formation(seed=seed), seed=seed, timings=timings)
        trials.append(
            {"seed": seed, "rates": evaluate(model.act), "loop_seconds": timings}
        )
        if seed == 0:
            replay(model.act)
    print(
        json.dumps(
            {"teams_per_trial": 512, "ticks_per_team": 32, "trials": trials}, indent=2
        )
    )


if __name__ == "__main__":
    main()
