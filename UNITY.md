# Train a Unity player from PlayAgents

Start with a **trusted, already built** game that exposes ML-Agents decisions. Use the Python extra `unity`. Add `export` for ONNX. PlayAgents starts one local process at a time, speaks version 1.5.0 of the ML-Agents protocol and stops the player when the session ends. The training path runs without the Unity Editor, a separate Python trainer or a second virtual environment.

## Check your build

Use the path to your .app or executable. Omit `--scene` for the default scene of your build.

```sh
uv run --locked --extra unity playagents unity ./MyGame.app --check-only --logs dist/player
uv run --locked --extra unity playagents unity ./MyGame.app --updates 40 --save agent.pt
uv run --locked --extra unity --extra export playagents unity ./MyGame.app --load agent.pt --onnx agent.onnx
```

The first command exercises 256 synchronous decisions with legal random actions. Inspect `game` for sensor widths, controls, lane count and behavior names. Check `check` for completed episodes and time limits. Raise `--steps` if your game has long episodes. Test the first terminal transition before a long run. Zero completed episodes can be normal for short checks.

The game must be able to run in batch mode without graphics, accept the ML-Agents port argument and use a behavior configured to accept external decisions. A regular game executable without such an integration cannot be trained this way. `--logs DIR` retains player logs for troubleshooting. The default is a temporary directory. Increase `--timeout` for slow startup. This is the maximum wait in seconds between a command and the next message, including startup. Use `--time-scale 1` to diagnose simulations that become unstable when accelerated. The default requested scale is 20.

The server listens on a private ephemeral port on 127.0.0.1. The protocol has no authentication. Use a trusted machine. Launching a player runs its code with your permissions. Supply the executable directly. Never point a publicly accessible service at arbitrary game paths.

## Reproduce the examples on macOS

Use the official [ML-Agents test environment registry](https://storage.googleapis.com/mlagents-test-environments/1.1.0/manifest.yaml). The download below is the macOS x86-64 player tested on Apple Silicon under Rosetta. Use a fresh directory for the archive. PlayAgents ships no player, game assets or Unity runtime.

```sh
mkdir -p dist/player
curl -fLsS https://storage.googleapis.com/mlagents-test-environments/1.1.0/darwin/Startup.zip -o dist/player/Startup.zip
echo '947d11ca1b3f86419e66ed9af5956e850cc39344fdb7705f1f392096343f251b  dist/player/Startup.zip' | shasum -a 256 -c - && unzip -q dist/player/Startup.zip -d dist/player
PLAYER=dist/player/Startup/Startup.app
uv run --locked --extra unity playagents unity "$PLAYER" --scene WallJump --shared --check-only
uv run --locked --extra unity --extra export playagents unity "$PLAYER" --scene Basic --updates 20 --candidates 3 --steps 256 --time-scale 50 --save dist/player/basic.pt --onnx dist/player/basic.onnx
uv run --locked --extra unity --extra export playagents unity "$PLAYER" --scene 3DBall --updates 128 --steps 256 --time-scale 50 --save dist/player/ball.pt --onnx dist/player/ball.onnx
```

Example names expand to the registry's scene paths. Pass a full `.unity` asset path if the path differs. The scene argument only works for builds that implement this selector.

One training block contains 32 ticks per lane. Discrete games default to PPO and can use `--algo a2c`. Continuous games use SAC. With `--candidates 3` the player launches three training sessions with successive seeds. Each candidate plays a new validation session from seed 10000. The actor with the largest fixed-horizon return per lane wins, taking the earliest candidate on ties. Validation and final evaluation use different seeds. Set `--validation-seed` and `--eval-seed` to change them. With a single candidate, the validation phase is skipped.

Two new player launches compare random actions against the chosen actor. Both receive the same evaluation seed, 1700 by default. Physics may vary across launches. `return_per_lane` includes all rewards over the fixed budget. `mean_completed_return` only counts completed episodes and is null if none ended. The terminal and truncation counts distinguish failures in 3DBall from time limits. The same interpretation of terminals will not apply to every game.

Use `--csharp agent.zip` for a [portable C# implementation](CSHARP.md) with its weights. With `--onnx`, ONNX Runtime supplies the actions for the actor evaluation. PlayAgents checks each discrete decision against PyTorch after masking, or checks continuous controls within absolute tolerance 0.00001. The graph has one observation input and emits logits or normalized actions, one agent at a time. Inference runs in Python. The graph does not include ML-Agents Behavior Parameters metadata. Editor inference is a [separate experimental sample](unity/README.md).

## Python API

```python
import playagents as pa

with pa.from_unity("./MyGame.app", seed=7, time_scale=10) as game:
    print(game.names, game.sensors, game.branches)
    print(pa.check_game(game, steps=256))
    actor = pa.train(game, updates=40, seed=7)
    pa.save(actor, "agent.pt")
    pa.export_onnx(actor, game, "agent.onnx")
```

Always use a context manager. The session owns the child process and the gRPC listener. A reset starts a new episode in that process. To request the initial random stream again, create another session. The Python `scene` argument takes the literal Unity asset path.

## Boundaries

- Supply one or more fixed-length vector sensors in stable order. The bridge concatenates them in wire order. Use the same order when deploying a model.
- The number of decisions per batch stays constant. Terminal-only exchanges are allowed. Agent IDs may change after a terminal. PlayAgents matches surviving agents by behavior and ID and restores the requested action order on every tick.
- Discrete branches are flattened in Cartesian product order with the last branch varying fastest. The adapter rejects more than 32 branches or 4096 joint actions. A blocked branch choice blocks every joint action containing it. `game.controls(ids)` decodes the branch values. Continuous actions use [-1, 1].
- By default one behavior is required. Only set `shared=True` or `--shared` when the sensors, controls and objectives have the same meaning across behaviors. The player can change an agent's behavior at episode boundaries. There is one shared actor and no team reward calculation.
- Visual observations, mixed controls, asynchronous batches, group rewards and trainer YAML are unsupported. The player process cannot be resumed from a built-in game checkpoint.

## Protocol and tests

The [wire schema](src/playagents/unity_schema.pb) contains the declarations needed for UnityMessageProto. See the [attribution](src/playagents/NOTICE.txt) and [upstream declarations](https://github.com/Unity-Technologies/ml-agents/tree/release_22/protobuf-definitions). To check the descriptor set against the pinned [1.1.0 wheel](unity/Basic.md#reproduce-on-macos), run `uv run --locked --extra unity python tools/unity_schema.py dist/basic/api.whl --check`. The generator verifies the wheel digest and extracts declarative fields without executing the client.

CI exercises serialized messages, a separate gRPC peer process, failure handling, action order, masks, resets and inference. The heavyweight integration uses the prebuilt player separately. Run `uv run --locked --all-extras python examples/benchmark_unity.py "$PLAYER"` to reproduce the [local report](benchmarks/unity-m5.json).

### Local results

On Apple M5 the ten 256-tick input checks completed 36,608 agent transitions across Basic, 3DBall, 3DBallHard, PushBlock, Pyramids, Hallway, WallJump, Crawler, Walker and Worm. These checks cover communication. Pyramids, Hallway and Worm had no completed episodes in this short probe.

| Training experiment | Training transitions | Random return per lane | Actor return per lane | ONNX decisions |
|---|---:|---:|---:|---:|
| Basic, three PPO candidates | 1,920 | 0.14 | 33.44 | 256 |
| 3DBall, one SAC candidate | 49,152 | 12.03 | 25.60 | 3,072 |

Both evaluations used 256 ticks from seed 1700. Basic selected seed 1 and completed 36 episodes with mean return 0.93. All discrete actions matched. In 3DBall, random controls produced 148 falls and the actor produced zero. The largest absolute difference in continuous actions was below 0.0000003. Reloading each saved actor in another process reproduced its evaluation. This tests two training recipes on one platform.

### Matched player throughput

The [profile](benchmarks/player-profile-m5.json) compares this bridge against the [reference Python client recipe](unity/Basic.md#reproduce-on-macos) on the same machine. Each row uses the median of three 512-tick measurements, each after a reset and 64 warm-up ticks. Both clients consumed the same prerecorded controls. Digests of observations, rewards and done flags matched for every paired trial.

| Game | Lanes | Reference ticks/s | Direct ticks/s | Ratio |
|---|---:|---:|---:|---:|
| Basic | 1 | 1,141.9 | 2,165.4 | 1.90× |
| 3DBall | 12 | 273.4 | 500.1 | 1.83× |

A tick includes Unity simulation, the local RPC, terminal-only exchanges and adapter work. Startup, resets, training, hashing and policy inference are outside the timer. The reference uses the older Python protobuf stack. This comparison only applies to these two local recipes.

To rerun, use the `PLAYER` variable above and the [pinned API wheel](unity/Basic.md#reproduce-on-macos) for the second command.

```sh
uv run --locked --extra unity python examples/profile_player.py "$PLAYER" --output dist/player/direct.json
uv run --locked --with grpcio==1.86.1 --with protobuf==3.20.3 --with onnx==1.17.0 python examples/profile_player.py "$PLAYER" --api-wheel dist/basic/api.whl --output dist/player/reference.json
```

### Explore a harder multi-branch player

```sh
uv run --locked --extra unity python examples/compare_walljump.py "$PLAYER" --seed 0 > dist/player/wall-0.json
```

This experiment deliberately uses one shared PPO actor across the two WallJump behaviors and all 54 joint actions. Both recipes collect 393,216 transitions from 24 lanes. Each keeps seven candidate actors, compares them on a fresh 256-tick validation player with seed 10000 and scores the selected policy over 1,024 ticks from seed 1700. Repeat with other training seeds. A single run can take several minutes.

The second recipe tries a smaller learning rate, longer rollouts, fewer optimization epochs and smaller minibatches. It borrows settings from the [upstream WallJump example](https://github.com/Unity-Technologies/ml-agents/blob/release_22/config/ppo/WallJump.yaml). PlayAgents keeps the same 64-unit network and shared policy across both recipes. The experiment compares complete training configurations. It cannot attribute a change to one parameter. Large negative returns, runs with no completed episodes and frequent timeouts all warrant inspection. A higher fixed-horizon score can reflect avoiding falls without consistently reaching the goal.
