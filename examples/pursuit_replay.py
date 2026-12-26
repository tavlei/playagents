"""Matched random, PPO and A2C play on faster Pursuit trajectories."""

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from playagents.cli import experiment
from playagents.pursuit import Pursuit

COLORS = ("#ff9989", "#54edc3", "#95b5ff")
FONT = ImageFont.load_default(size=17)


def render(paths, target, counts, tick, locked):
    frame = Image.new("RGB", (936, 380), "#080d19")
    d = ImageDraw.Draw(frame)
    for i, (label, color) in enumerate(zip(("Random", "PPO", "A2C"), COLORS)):
        x = 14 + i * 308
        d.text((x + 6, 20), label, color, font=FONT)
        d.text(
            (x + 282, 20),
            f"{counts[i]:02} / {tick:02}",
            "white",
            font=FONT,
            anchor="rt",
        )
        d.rounded_rectangle((x, 56, x + 290, 346), 14, "#101c30", outline="#263651")
        for k in range(11):
            for j in range(11):
                px, py = x + 25 + 24 * k, 81 + 24 * j
                d.ellipse((px - 1, py - 1, px + 1, py + 1), "#31415c")

        def point(v, x=x):
            return (x + 25 + int(v[0] * 240), 81 + int(v[1] * 240))

        cx, cy = point(target)
        d.ellipse(
            (cx - 25, cy - 25, cx + 25, cy + 25),
            fill="#133932" if locked[i] else "#292938",
            outline=color if locked[i] else "#ba9654",
            width=2,
        )
        trail = [point(v[i]) for v in paths[-10:]]
        d.line(trail, color, width=3)
        px, py = trail[-1]
        d.ellipse((px - 8, py - 8, px + 8, py + 8), color, outline="white", width=2)
        d.polygon(
            [(cx, cy - 7), (cx + 7, cy), (cx, cy + 7), (cx - 7, cy)],
            "#ffd46f",
            outline="#735133",
        )
        d.rectangle((x + 4, 357, x + 286, 361), "#23344a")
        if counts[i]:
            d.rectangle((x + 4, 357, x + 4 + 282 * counts[i] // 32, 361), color)
    return frame


def main():
    agents = [experiment("pursuit", a, 128, 0, 40)[0] for a in ("ppo", "a2c")]
    rng = np.random.default_rng(42)
    game = Pursuit(3, 42, speed=0.055)
    frames = []
    for _ in range(3):
        for array in (game.player, game.target, game.velocity):
            array[:] = array[0]
        obs = game.observe()
        paths = [game.player.copy()]
        counts = np.zeros(3, int)
        for tick in range(1, 33):
            actions = np.array(
                [rng.integers(9), agents[0].act(obs[1:2])[0], agents[1].act(obs[2:])[0]]
            )
            # On the last tick these references keep the final pre-reset positions.
            player, target = game.player, game.target
            obs, _, _ = game.step(actions)
            paths.append(player.copy())
            counts += game.locked
            frames.append(render(paths, target[0], counts, tick, game.locked))
    frames[0].save(
        "examples/pursuit.gif",
        save_all=True,
        append_images=frames[1:],
        loop=0,
        duration=([90] * 31 + [650]) * 3,
    )


if __name__ == "__main__":
    main()
