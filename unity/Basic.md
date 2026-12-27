# Unity ML-Agents Basic

[PlayAgents adapter](../src/playagents/basic.py) for one agent in the official prebuilt Basic scene. No editor license or asset import is needed for this experiment. The player runs Unity simulation and PlayAgents runs PPO over the ML-Agents Python API. This is separate from the [Catch inference sample](README.md).

## Reproduce on macOS

Tested with Python 3.12 on Apple M5 and the x86-64 player under Rosetta. Use only on a trusted, isolated network. The upstream communicator opens an unauthenticated gRPC listener on all interfaces. Run one instance at a time.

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
