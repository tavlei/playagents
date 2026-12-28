# PlayAgents

Train game agents on a laptop. Compare PPO, A2C and SAC across four batched games or bring your own Gymnasium environment. Watch evaluations in a local dashboard, export actors to ONNX or [standalone C#](CSHARP.md) and train a prebuilt Unity player directly.

![PlayAgents Studio comparing two trained drivers on a matched circuit](examples/studio.png)

## Start Studio

```sh
git clone https://github.com/tavlei/playagents.git
cd playagents
uv run --locked --extra export playagents studio
```

Open [Studio](http://127.0.0.1:8765/). Choose [Race the agent](RACING.md#race-the-agent) to drive against the sample right away, or click **Train agent** to make your own opponent. After a race you can [teach a new policy from your own driving](IMITATION.md). For reinforcement learning, pause to save a checkpoint, continue it as a new experiment, or compare a completed run with the sample. Download the actor, C# kit, ONNX graph, training state, report and offline replay from **Run files**. The dashboard and training run locally. A normal installation uses Python and PyTorch. Rust and Unity are optional.

[Developer guide and migration](GUIDE.md) · [Your game and Gymnasium](CUSTOM.md) · [Racing and Rust measurements](RACING.md) · [Unity player guide](UNITY.md) · [Release checklist](RELEASE.md)

## Pursuit

![Three policies following the same bouncing beacon](examples/pursuit.gif)

In **Pursuit**, each agent tries to stay inside the moving ring. The counters show ticks in range. Each panel uses the same starting positions and target trajectory. Rebuild this demo with `uv run examples/pursuit_replay.py`.

## Bring a Unity game

Use a trusted headless build that exposes synchronous vector observations via the ML-Agents 1.5.0 protocol. Replace the sample path with the executable or macOS application.

```sh
uv run --locked --extra unity playagents unity ./MyGame.app --check-only
uv run --locked --extra unity --extra export playagents unity ./MyGame.app --updates 40 --save agent.pt --onnx agent.onnx
```

The [player guide](UNITY.md) includes Basic, 3DBall and WallJump examples and the exact scope of the integration. In a [matched local profile](UNITY.md#matched-player-throughput) the direct bridge completed 1.83–1.90× as many player ticks per second as the reference Python client in 3DBall and Basic. No Editor setup is required for a prebuilt player. For custom game rules, [train the same C# Catch code](unity/README.md#train-on-the-shared-c-rules) with .NET 10. An [experimental Unity 6 sample](unity/README.md) covers Editor inference separately.

## More commands

With [uv](https://docs.astral.sh/uv/) installed, run from the checkout

```sh
uv run --locked playagents playground
uv run --locked playagents compare
uv run --locked playagents train --game pursuit --algo a2c --save pursuit.pt
uv run --locked playagents eval --game pursuit pursuit.pt
uv run --locked playagents bench --game pursuit
```

### Interactive playground

Open the generated `playground.html` in a browser. It contains both trained actors and runs offline. Drag the beacon in any arena to steer all three targets. Pause, step one tick, or adjust the target speed to restart the experiment. The score is the fraction of ticks inside the ring since the last restart.

Use `playagents playground --seed 7 --updates 10 --output short.html` for a shorter training budget. The browser uses JavaScript numbers and a separate trajectory generator. Use the Python comparison for reproducible benchmark scores.

### Comparing training recipes

`compare` trains each recipe with 128 parallel games for 40 blocks of 32 ticks each. Use `--seeds 0 1 2`, `--envs` and `--updates` to vary the experiment. Each trial uses 163,840 transitions by default. Agents move up to 0.08 per axis each tick. Reward is one point inside the 0.105 radius, minus distance on every tick. The beacon travels 0.035 units per tick in training and 0.055 in evaluation.

| Policy | Mean time in range | Simulation share of loop |
| --- | ---: | ---: |
| Uniform random | 2.68% | — |
| PPO | 86.95% | 2.7% |
| A2C | 86.23% | 4.3% |

[Raw sample on Apple M5](benchmarks/pursuit-m5.json). Each learned policy is evaluated greedily on the same 512 episodes. Scores average three training seeds. Random uses one seeded stream. PPO shares a trunk and runs four epochs per 32 ticks. A2C uses independent networks and one full-batch update every four ticks. Equal samples imply different compute budgets. Three seeds on one game cannot establish an algorithm ranking.

The JSON separates environment steps, policy sampling, rollout bookkeeping including advantage estimation, and optimization. Loop shares exclude initialization. Total training seconds include setup and may include one-time PyTorch costs. At these batch sizes even removing simulation time entirely would save under 5% of the loop. Profile more demanding games before adding a native engine.

### Formation · two-agent escort

![Two agents hold rotating positions around one beacon](examples/formation.gif)

Run `uv run --locked python examples/formation.py` to train three PPO seeds, print JSON timings and scores, and regenerate this replay with seed 0. Use the Python API, this example or `playagents train --game formation`.

Each pair shares a policy. Agents observe their own displacement and their partner's displacement from assigned slots. Both earn a bonus when they occupy their slots simultaneously. The slots rotate around a bouncing beacon. This measures following a prescribed formation. It does not establish that agents learned to communicate.

[Apple M5 trial data](benchmarks/formation-m5.json) for 64 teams, 40 updates and 163,840 agent transitions per seed. Evaluation uses the same 512 episodes of 32 ticks per comparison. The score counts ticks with both agents in position. Random actions use a fixed stream across runs.

| Team | Mean time in formation |
| --- | ---: |
| Two random agents | 0.09% |
| PPO and random | 2.57% |
| Two PPO agents | 82.87% |

### Catch

![Random and trained policies on six identical starts](examples/catch.gif)

Run `uv run playagents train --save catch.pt` for the default Catch PPO recipe. Rebuild the replay with `uv run examples/replay.py`.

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

To [connect your own game](CUSTOM.md), pass a batched environment to `pa.check_game` or use the optional Gymnasium bridge. Both support discrete action masks and time-limit bootstrapping.

```sh
uv run --locked --extra gym playagents gym CartPole-v1 --envs 32 --updates 200 --select-every 25 --save pole.pt
uv run --locked --extra gym playagents gym Pendulum-v1 --envs 4 --updates 256
```

The CLI defaults to Catch for train, eval and bench. Pass the same game to train and eval. Use `--save` for inference weights or `--checkpoint` for [resumable training](GUIDE.md#interrupt-and-continue-training). CPU training uses one Torch thread. No game engine or GPU required.

## Catch reference measurements

On Apple M5, Python 3.12.11, NumPy 2.5.5 and Torch 2.16.0, the default Catch trainer produced the following results. Repeat with `uv run playagents train --seed 0` and change the seed. Timing includes model and optimizer initialization, collection and optimization. Imports, evaluation and checkpoint writing are excluded.

| Seed | Transitions | Seconds | Greedy catches |
| --- | ---: | ---: | ---: |
| 0 | 163,840 | 1.642 | 81/81 |
| 1 | 163,840 | 1.528 | 81/81 |
| 2 | 163,840 | 1.930 | 81/81 |

The default simulation benchmark measured 202.5 million individual lane transitions/s (median of five runs, 4,096 lanes, 2,000 ticks per run after 64 warmup ticks). It cycles through 64 precomputed action batches and includes auto-reset. This tiny integer game measures NumPy throughput. Training includes policy inference and gradient updates and ran at roughly 100,000 transitions/s. Neither result predicts Unity throughput.

## Roadmap

1. Run the Catch parity check in a licensed Unity editor and expand Basic stability tests.
2. Extend testing to additional player and protocol versions.
3. Profile transport and simulation separately on larger environments.

## Contributing

Run `uv run --locked --all-extras pytest -q`, `uv run ruff check` and `uv run ruff format --check`. Include seeds, episode rules, hardware, sample budget and a baseline with performance changes. Small playable environments and reproducible failure cases are welcome.

[Apache 2.0](LICENSE)
