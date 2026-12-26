"""Render matched games from the actual random and trained policies."""

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from playagents.game import Catch
from playagents.ppo import train


def draw(players, target, tick, scores):
    im = Image.new("RGB", (720, 348), "#0a1020")
    pen = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=22)
    for i, (name, color) in enumerate([("Random", "#f09888"), ("PPO", "#67edcd")]):
        left = 24 + 348 * i
        pen.text((left, 17), name, color, font)
        pen.text((left + 322, 17), f"{scores[i]:02}", color, font, anchor="rt")
        pen.rounded_rectangle((left, 57, left + 322, 325), 12, "#151f35")
        for k in range(9):
            for j in range(9):
                x, y = left + 25 + 34 * k, 84 + 25 * j
                pen.ellipse((x - 1, y - 1, x + 1, y + 1), "#38445c")
        x, y = left + 25 + 34 * int(target), 84 + 25 * tick
        pen.polygon([(x, y - 11), (x + 9, y), (x, y + 11), (x - 9, y)], "#ffdc73")
        p = left + 25 + 34 * int(players[i])
        pen.rounded_rectangle((p - 16, 296, p + 16, 305), 4, color)
    return im


def main():
    torch.set_num_threads(1)
    agent = train(Catch(128))
    game = Catch(2, seed=12)
    rng = np.random.default_rng(17)
    frames = []
    scores = np.zeros(2, dtype=int)
    for _ in range(6):
        game.reset()
        game.player[1] = game.player[0]
        game.target[1] = game.target[0]
        target = game.target[0]
        frames.append(draw(game.player, target, 0, scores))
        for t in range(1, 9):
            actions = agent.act(game.observe())
            actions[0] = rng.integers(3)
            # The game replaces the paddle array on auto-reset.
            players = game.player
            _, rewards, _ = game.step(actions)
            scores += rewards > 0
            frames.append(draw(players, target, t, scores))
    frames[0].save(
        "examples/catch.gif",
        save_all=True,
        append_images=frames[1:],
        duration=([140] * 8 + [510]) * 6,
        loop=0,
    )
    print(scores)


if __name__ == "__main__":
    main()
