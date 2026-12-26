# PlayAgents

Train a game agent on your laptop and test it against every starting position in a tiny arcade game. Early experimental Python framework for batched game simulation and reinforcement learning.

Inspired by Unity ML-Agents. PlayAgents is an independent project. The first prototype runs standalone. Unity projects will need a future adapter.

![Random and trained policies on six identical starts](examples/catch.gif)

Recreate the replay with `uv run examples/replay.py` from the repository root.

## First run

Install [uv](https://docs.astral.sh/uv/), then run

```sh
git clone https://github.com/tavlei/playagents.git
cd playagents
uv run --locked playagents train --save catch.pt
uv run --locked playagents eval catch.pt
uv run --locked playagents bench
```

Catch drops a spark into one of nine columns. The paddle has eight moves to get there. A catch earns +1, a miss costs 1. Each episode starts with independent, uniformly distributed paddle and spark positions. Evaluation uses the greedy policy on all 81 pairs. A policy moving uniformly at random catches 1 in 9 on average because the spark is independent of its final position.

## Your own game

```python
import torch
from playagents.game import Catch
from playagents.ppo import train

torch.set_num_threads(1)
game = Catch(size=128, seed=7)
agent = train(game, seed=7, updates=40)
obs = game.reset()
obs, rewards, done = game.step(agent.act(obs))
```

Replace Catch with any implementation of [Game](src/playagents/game.py). Set size, features and actions. Return fresh float32 observations shaped (size, features) from reset. Accept one discrete action per lane. Return fresh arrays for next observations, float32 rewards and boolean terminal flags from step. Reset terminal lanes immediately. PPO retains references during collection. Time-limit truncation requires separate bootstrapping and is currently unsupported.

The CLI targets Catch. Checkpoints contain policy weights for inference only. CPU training uses one Torch thread. No game engine or GPU required.

## Reference measurements

On Apple M5, Python 3.12.11, NumPy 2.5.5 and Torch 2.16.0, the default Catch trainer produced the following results. Repeat with `uv run playagents train --seed 0` and change the seed. Timing includes model and optimizer initialization, collection and optimization. Imports, evaluation and checkpoint writing are excluded.

| Seed | Transitions | Seconds | Greedy catches |
| --- | ---: | ---: | ---: |
| 0 | 163,840 | 1.642 | 81/81 |
| 1 | 163,840 | 1.528 | 81/81 |
| 2 | 163,840 | 1.930 | 81/81 |

The default simulation benchmark measured 202.5 million individual lane transitions/s (median of five runs, 4,096 lanes, 2,000 ticks per run after 64 warmup ticks). It cycles through 64 precomputed action batches and includes auto-reset. This tiny integer game measures NumPy throughput. Training includes policy inference and gradient updates and ran at roughly 100,000 transitions/s. Neither result predicts Unity throughput.

## Roadmap

1. Add a game with moving targets and held-out scenarios. Compare PPO and a second algorithm at equal sample budgets across multiple seeds.
2. Connect one Unity ML-Agents scene. Verify observations, action masks, episode boundaries and inference round trips before claiming compatibility.
3. Profile simulation, transport and optimization separately. Use identical scenes and report time to a target score before choosing a native backend.

## Contributing

Run `uv run pytest -q`, `uv run ruff check` and `uv run ruff format --check`. Include seeds, episode rules, hardware, sample budget and a baseline with performance changes. Small playable environments and reproducible failure cases are welcome.

[Apache 2.0](LICENSE)
