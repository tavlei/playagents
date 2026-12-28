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

The ONNX graph takes one float32 observation [1, 7] and emits deterministic actions [1, 2] after tanh. Checkpoints are actor weights for evaluation. They exclude optimizer and replay state. Use only trusted checkpoints.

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
