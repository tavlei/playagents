# Racing

Each car navigates its own closed course. Three waves with independent random phases define the road radius at 128 angular samples. Between samples the radius is linearly interpolated. This is a lightweight radial arcade simulation with steering inertia and speed control. It has no vehicle collisions, slip or rigid-body tire physics.

One episode lasts 128 ticks. Steering and throttle are floats in [-1, 1]. A throttle of -1 coasts toward zero. The observation encodes lateral error, forward speed, lateral drift, three upcoming radius changes and remaining time. Off-road cars retain 35% of forward speed. Reward is retained speed minus 0.85 times the absolute error in road half-widths and 0.04 times squared steering. At timeout every car resets. The observation includes remaining time and this is a finite-horizon task.

```python
import playagents as pa

env = pa.make("Racing-v1", num_envs=64, seed=0)
actor = pa.train(env, algo="sac", updates=40, seed=0)
print(pa.evaluate(actor, "racing"))
pa.save(actor, "driver.pt")
pa.export_onnx(actor, env, "driver.onnx")
```

```sh
uv run playagents train --game racing --algo sac --envs 64 --save driver.pt
uv run playagents eval driver.pt --game racing
uv run --extra export playagents export driver.pt driver.onnx --game racing
uv run playagents bench --game racing --backend python --envs 1024
```

The ONNX graph takes one float32 observation [1, 7] and emits deterministic actions [1, 2] after tanh. Use `--save` to write inference weights and `--checkpoint` for resumable training, including the optimizers and replay state. Use only trusted checkpoints.

## Race the agent

![A driver in blue chasing the recorded policy in green](examples/race.png)

Launch `uv run --locked playagents studio` and select a Racing evaluation. Choose **Race the agent** in the replay legend. The blue car is yours. The green car follows the selected policy's recorded path from the same starting point. Pick Ember, Marina or Ridge before starting, or advance to the next track after finishing.

- Hold **Left** or **A** to steer away from the center, **Right** or **D** to steer toward it. Release to let steering drift decay.
- Throttle is automatic. Hold **Down** or **S** to brake. On a touchscreen, hold **Out**, **In** or **Brake**. You can brake and steer together.
- Press **P** or use the pause button to stop the clock. Switching away pauses the race. Press **Esc** to close it.

The winner travels farther in 128 ticks. The browser advances eight ticks per second. This gives a 16-second run. The result depends on distance, while the SAC reward also accounts for lateral error and steering. Both cars use the same track and initial radius. A frozen recording keeps the rival stable if training continues.

After the finish, **Save driving data** downloads a local JSON file with the track, starting radius and all 128 steering and throttle pairs. Choose [Train on my best drive](IMITATION.md) in the live Studio to learn from your controls. The recording stays in the browser until downloaded or submitted for local training. Use **Run files → Replay** in a completed Studio run to get an HTML file with the race included. It works offline.

## Native benchmark

Put stable rustc and a linker on PATH for the optional `--backend rust` mode. The first use compiles the packaged kernel into a temporary library. Track generation, validation, episode boundaries and training remain in Python.

Run `uv run python examples/benchmark_racing.py` for [the matched experiment](benchmarks/racing-m5.json). Simulation rates use five samples with 1,024 cars, precomputed controls and resets. Training uses one Torch thread, 64 cars, 40 blocks of 32 ticks and one SAC update per tick after replay warmup. Both backends are warmed up. Timings include model setup and training, exclude compilation, environment construction and evaluation. Backend order alternates.

| Apple M5 | Python | Rust |
|---|---:|---:|
| Simulation transitions/s | 8,731,654 | 42,689,321 |
| Median training time | 1.984 s | 1.908 s |
| Mean laps on 128 tracks, seed 0 | 1.769 | 1.769 |
| Seed 1 | 1.789 | 1.789 |
| Seed 2 | 1.779 | 1.779 |

The fixed evaluation course generator uses seed 9031. Uniform random controls averaged 0.377 laps. On these three training seeds all trained actors stayed within the track on the evaluation set. The small difference in training time could be hardware noise. Use the Python default unless profiling your workload supports the extra build dependency.
