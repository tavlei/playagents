# Tavlei RL

Train a game agent on your laptop and test it against every starting position in a tiny arcade game. Early experimental Python framework for batched game simulation and reinforcement learning.

## First run

Install [uv](https://docs.astral.sh/uv/), then run

```sh
git clone https://github.com/tavlei/rl.git
cd rl
uv run --locked tavlei train --save catch.pt
uv run --locked tavlei eval catch.pt
uv run --locked tavlei bench
```

Catch drops a spark into one of nine columns. The paddle has eight moves to get there. A catch earns +1, a miss costs 1. Each episode starts with independent, uniformly distributed paddle and spark positions. Evaluation uses the greedy policy on all 81 pairs. A policy moving uniformly at random catches 1 in 9 on average because the spark is independent of its final position.

## Your own game

```python
import torch
from tavlei_rl.game import Catch
from tavlei_rl.ppo import train

torch.set_num_threads(1)
game = Catch(size=128, seed=7)
agent = train(game, seed=7, updates=40)
obs = game.reset()
obs, rewards, done = game.step(agent.act(obs))
```

Replace Catch with any implementation of [Game](src/tavlei_rl/game.py). Set size, features and actions. Return fresh float32 observations shaped (size, features) from reset. Accept one discrete action per lane. Return fresh arrays for next observations, float32 rewards and boolean terminal flags from step. Reset terminal lanes immediately. PPO retains references during collection. Time-limit truncation requires separate bootstrapping and is currently unsupported.

The CLI targets Catch. Checkpoints contain policy weights for inference only. CPU training uses one Torch thread. No game engine or GPU required.

## Contributing

Run `uv run pytest -q`, `uv run ruff check` and `uv run ruff format --check`. Include seeds, episode rules, hardware, sample budget and a baseline with performance changes. Small playable environments and reproducible failure cases are welcome.

[Apache 2.0](LICENSE)
