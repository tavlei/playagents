# Developer guide

## Studio

From the checkout run `uv run --locked playagents studio` and visit the loopback address it prints. Studio includes a recorded SAC run. Choose Racing, Catch, Pursuit or Formation, then select an algorithm. Train another seed, then choose a saved run from the same game for a matched overlay. The lime trace is the selected policy, blue the comparison and orange a random baseline. Use the slider to scrub, the track menu to change scenes and the speed menu to slow the replay. Pursuit shows a moving target instead of a road.

The dashboard updates after each four blocks and the final block. One block is 32 ticks per lane. Each preview reruns the current policy on a fixed scenario, so these are evaluation replays rather than live training trajectories. Performance curves use 128 fixed Racing circuits or 512 Pursuit episodes. Formation evaluates 512 teams. Catch checks all 81 starts. Evaluation and rendering add wall time. For throughput use the standalone benchmarks.

Studio serializes training jobs, runs on CPU and listens only on 127.0.0.1. Keep it on a trusted personal machine. Do not expose it via a reverse proxy. Use `--port 8766` if needed. Completed runs live in `runs/<id>/` under the working directory or a directory selected with `--runs`. Each completed run has actor weights, a training checkpoint, JSON metrics and a portable offline replay. With ONNX installed, Studio also writes an ONNX actor. Launch with `uv run --locked --extra export playagents studio` to enable it. Download artifacts from Run files. The latest 20 valid records and the sample load on startup. Earlier files remain on disk.

**Pause playback** stops the replay only. **Pause training** waits for a checkpoint, typically up to four blocks. **Continue as new run** creates a copy starting from that state and runs the number of extra blocks requested. The original is kept for comparison. A fork includes the parent curve, while elapsed seconds refer to the new segment. **Cancel** stops at the next callback, keeping any committed checkpoint. Ctrl+C requests a pause before closing Studio. After a crash reopen the same directory and continue any run that reached a checkpoint. Runs made in RC1 still replay, but their actor files lack optimizer state. Avoid sharing a run directory between servers.

## Python and command line

| Game | Default / supported policies | Evaluation |
|---|---|---|
| catch | PPO, A2C | catches across 81 starts |
| pursuit | PPO, A2C | fraction in range |
| formation | PPO, A2C | two agents simultaneously in assigned slots |
| racing | SAC | laps, return and off-road fraction |

Pass an even lane count for Formation. Adjacent lanes share a game. For example, 128 lanes train 64 teams. Actor files written with `--save` contain inference weights. Load only trusted files.

```python
import playagents as pa

env = pa.make("pursuit", num_envs=128, seed=0)
policy = pa.train(env, "ppo", updates=40, seed=0)
pa.save(policy, "pursuit.pt")
restored = pa.load("pursuit.pt", "pursuit")
print(pa.evaluate(restored, "pursuit"))
```

## Interrupt and continue training

```sh
uv run playagents train --game racing --envs 64 --updates 20 --checkpoint run.ckpt --checkpoint-every 5
uv run playagents resume run.ckpt --updates 20 --checkpoint continued.ckpt --save actor.pt
uv run playagents eval continued.ckpt --game racing
```

The resumed run adds 20 blocks to the number already completed. Both `eval` and `export` accept an actor or training file. Only full training files support `resume`. By default each checkpoint is replaced atomically every ten blocks and once at completion. An interruption before the first checkpoint cannot be recovered. To update a training file in place specify it as both the resume source and the checkpoint destination. Use a separate actor path.

```python
import playagents as pa

env = pa.make("racing", num_envs=64, seed=3)
pa.train(env, seed=3, updates=20, checkpoint="run.ckpt", checkpoint_every=5)
print(pa.checkpoint_info("run.ckpt"))
policy = pa.resume("run.ckpt", updates=20, checkpoint="continued.ckpt")
```

Snapshots cover the four built-in games on CPU. They include the environment, RNGs, networks, optimizer state and, for SAC, both critics, target weights and populated replay rows. Restore on the same software stack and backend for exact comparisons. The Rust backend still needs a compiler. Do not load untrusted files. Custom environments and live Unity processes require their own snapshot protocol.

## Architecture

`api.make` creates a batch of games. A training loop calls reset and step. A discrete actor predicts action logits. A continuous actor predicts Gaussian parameters and uses squashed means for evaluation. PPO and A2C collect on-policy transitions. SAC samples a ring buffer, trains twin critics and updates target weights. Actor export removes the value or variance head. Training uses one PyTorch CPU thread and sets the process-wide Torch seed. Use separate processes for independent concurrent experiments.

For a custom game, implement the [batch interface](src/playagents/game.py). Emit new float32 observation and reward arrays and boolean terminal flags. Auto-reset finished lanes. Use a discrete integer per lane, or set continuous to True and accept a matrix of controls in [-1,1]. For truncated SAC transitions also supply boolean truncated and final_obs arrays as in [Ball](src/playagents/ball.py). Provide your own evaluation function for unregistered games.

## Coming from Unity ML-Agents

1. Keep the original project and training configuration. PlayAgents currently supports the two documented prebuilt scenes. It does not read trainer YAML or replace the Unity package.
2. Follow [Basic and 3DBall](unity/Basic.md) from a trusted network. These examples use a separately downloaded, hash-checked Python client. No Unity binaries ship in the wheel.
3. For Basic check behavior name, 20 vector features and a single 3-way action. For 3DBall check eight features, two continuous controls and the stable platform IDs. Validate individual resets before increasing the budget. Active action masks, image observations and arbitrary multi-branch scenes are unsupported.
4. Compare the random baseline with fresh evaluation episodes. Check every exported actor against the training model. External ONNX Runtime drives the prebuilt player over the Python connection. The exported graphs do not include Behavior Parameters metadata.
5. For custom C# game rules see [Catch](unity/README.md). The standalone .NET host is tested. Editor-side Sentis compilation and playback remain experimental and unverified.

## Testing and contribution

Use Python 3.11–3.13 and uv. Run `uv sync --locked --extra export`, then use `uv run --locked --extra export` with `ruff check`, `ruff format --check` and `pytest -q`. Rust parity uses rustc, browser action checks use Node, and the C# tests require .NET 10. Missing optional toolchains can skip those checks. The Unity integration runs are separate. For new algorithms include a seed list, held-out metrics, transitions and timings. Avoid checking in model weights, local runs, environment binaries or access credentials.


With Chrome installed, run `uv run --locked --extra export --with playwright==1.66.1 python tools/verify_studio.py` to exercise the real UI against a temporary server. Add `--output dist/verification` to retain screenshots and downloaded files.
