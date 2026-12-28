# Unity ML-Agents Basic

For new experiments use the [direct player bridge](../UNITY.md). The instructions below reproduce the original comparison through the upstream Python client.

[PlayAgents adapter](../src/playagents/basic.py) for one agent in the official prebuilt Basic scene. No editor license or asset import is needed for this experiment. The player runs Unity simulation and PlayAgents runs PPO over the ML-Agents Python API. This is separate from the [Catch inference sample](README.md).

## Reproduce on macOS

Tested with Python 3.12 on Apple M5 and the x86-64 player under Rosetta. Use only on a trusted machine. These examples override the upstream gRPC listener to bind to 127.0.0.1. The channel has no authentication. Run one instance at a time.

Use a fresh directory under the ignored dist folder. These commands download the [official registry player](https://storage.googleapis.com/mlagents-test-environments/1.1.0/manifest.yaml) and [Python API wheel](https://pypi.org/project/mlagents-envs/1.1.0/) locally. Neither artifact is redistributed.

```sh
mkdir -p dist/basic
curl -fLsS https://storage.googleapis.com/mlagents-test-environments/1.1.0/darwin/Startup.zip -o dist/basic/Startup.zip
echo '947d11ca1b3f86419e66ed9af5956e850cc39344fdb7705f1f392096343f251b  dist/basic/Startup.zip' | shasum -a 256 -c - && unzip -q dist/basic/Startup.zip -d dist/basic
curl -fLsS https://files.pythonhosted.org/packages/1c/d6/65e4dec29de915c3cd1966d7c02fa2b09a24f762287db5231151f72671de/mlagents_envs-1.1.0-py3-none-any.whl -o dist/basic/api.whl
uv run --locked --with grpcio==1.86.1 --with protobuf==3.20.3 python examples/train_basic.py dist/basic/Startup/Startup.app --api-wheel dist/basic/api.whl --seed 0 --report dist/basic/result.json --save dist/basic/actor.pt
```

The script verifies the wheel hash before importing it directly from the zip. This experimental combination uses dependencies outside the wheel's declared Python, NumPy and gRPC ranges. Only the environment client used by Basic has been tested. The saved weights are a PyTorch state dict for a 20-input, 3-action Policy. The Catch and Pursuit CLI loaders do not load this checkpoint.

## Measured results

Each seed ran 20 PPO updates of 64 decisions. A separate random baseline and greedy evaluation ran for ten episodes each. These are mean undiscounted episode returns, not success probabilities. [Raw profiles](../benchmarks/basic-m5.json) include the Unity round trip and episode resets under simulation.

| Seed | Random | PPO |
| --- | ---: | ---: |
| 0 | 0.172 | 0.932 |
| 1 | 0.175 | 0.931 |
| 2 | -0.028 | 0.071 |

Seed 2 reached low-return episodes consistently. The experiment demonstrates transport and training with the player, with substantial variance at this budget. It does not verify Editor inference or other scenes. CI tests recorded transition patterns with synthetic inputs. Running the player is a separate local integration check.

The adapter requires one 20-element vector and one three-way discrete action. It rejects active masks, interrupted episodes and unexpected agent changes. Basic may send a terminal reward one exchange before a fresh decision. The adapter preserves the reward and advances once without another action to collect that observation.

## Select a policy and drive the Unity player with ONNX

Use the same local files as above. This example pins ONNX 1.17 for compatibility with the older protobuf runtime used by the environment client. Run from the project checkout with the default development dependencies (including ONNX Runtime).

```sh
uv run --locked --with grpcio==1.86.1 --with protobuf==3.20.3 --with onnx==1.17.0 python examples/train_basic.py dist/basic/Startup/Startup.app --api-wheel dist/basic/api.whl --seed 2 --updates 20 --restarts 3 --report dist/basic/selected.json --save dist/basic/selected.pt --onnx dist/basic/selected.onnx
```

The restart count includes the first candidate and defaults to one. Each candidate starts a fresh policy and optimizer with the next seed. The Unity process stays open with the original player seed. Candidates see successive episodes. The highest mean return across ten completed validation episodes wins, with the first candidate winning ties. Incomplete candidates are excluded. The selected policy plays ten fresh evaluation episodes.

With `--onnx`, the script exports the selected actor and opens it with ONNX Runtime on the Python side. The exported model supplies actions for ten additional episodes in the actual Unity player. Each action must agree with the PyTorch policy on the same observation. No weights are imported into Sentis or attached to Behavior Parameters.

### Equal training decisions on seed 2

For the control use `--updates 60 --restarts 1` and separate output paths. Each run used 3,840 training decisions. The restart run also spent 20 extra episodes on validation. [Full results and timings](../benchmarks/basic-restarts-m5.json) exclude evaluation from training loop times.

| Recipe | Validation means | Selected seed | PyTorch return | ONNX return | Matched ONNX actions |
| --- | --- | ---: | ---: | ---: | ---: |
| One long run | 0.071 | 2 | 0.070 | 0.070 | 30/30 |
| Three short runs | 0.071, 0.935, 0.071 | 3 | 0.930 | 0.930 | 70/70 |

This comparison deliberately revisits a weak seed. Two of the three short runs still found the lower reward. The result supports keeping multiple candidates for this example and does not establish a general benefit across games or seeds.

## Profile Unity exchanges

Run the three-candidate command above and summarize the generated report.

```sh
python3 examples/summarize_basic.py dist/basic/selected.json
```

The adapter samples the ML-Agents 1.1.0 cumulative timer for `UnityEnvironment.step → communicator.exchange` before and after each Unity step. One decision produces an ongoing or terminal exchange. After a terminal with no new decision, the adapter makes one extra exchange to obtain the next agent's observation. The report calls this extra exchange **respawn**. Counts exclude initialization, explicit resets and evaluation.

| Exchange | Calls per run | Mean ms, run 1 / 2 | Share of training loop, run 1 / 2 |
| --- | ---: | ---: | ---: |
| Ongoing | 3,028 | 0.576 / 0.567 | 23.48% / 23.56% |
| Terminal | 812 | 0.596 / 0.595 | 6.52% / 6.62% |
| Respawn | 812 | 5.385 / 5.332 | 58.87% / 59.36% |

[Run 1](../benchmarks/basic-exchanges-1.json) and [run 2](../benchmarks/basic-exchanges-2.json) repeated the same seeds on Apple M5 with the Intel macOS player under Rosetta. Each trained for 3,840 decisions and reproduced the same selected policy score of 0.930. The denominator includes policy sampling, rollout bookkeeping, optimization and all environment steps. Exchange times are already included in the simulation phase. Do not add them again.

The timer combines transport and waiting for Unity. It cannot isolate engine physics or pure network latency. Short episodes amplify the relative cost of getting a fresh decision. Profile episode turnover in the player before considering a native backend.

## Continuous control in 3DBall

With the same player and wheel, run the second scene separately.

```sh
uv run --locked --with grpcio==1.86.1 --with protobuf==3.20.3 --with onnx==1.17.0 python examples/train_ball.py dist/basic/Startup/Startup.app --api-wheel dist/basic/api.whl --output dist/ball --report dist/ball.json
```

The adapter assumes synchronized platforms with stable IDs, eight vector observations and two continuous actions. It reorders controls when the decision order changes and collects terminal-only exchanges before the next full batch. Interrupted platforms bootstrap from their final observations. The adapter rejects partial decision batches.

The [Apple M5 smoke run](../benchmarks/ball-m5.json) used seed 0, 12 platforms and 4,096 decisions per platform. Across 256 evaluation ticks per policy, the random policy dropped 144 balls in total. SAC and external ONNX Runtime each dropped zero. These are separate episodes. The script checks ONNX outputs against the PyTorch actor on each ONNX step. This single run verifies integration with the prebuilt player. It does not test native inference in the editor.
