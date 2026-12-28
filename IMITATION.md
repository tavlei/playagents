# Teach a driver by example

## Race, teach and compare

Run `uv run --locked --all-extras playagents studio`, open the printed address and choose **Race the agent**. Drive the blue car with the arrow keys or touch controls. At the finish, use **Next track** to record a different circuit or **Race again** to improve your attempt. See the [driving controls](RACING.md#race-the-agent).

Choose **Train on my best drive**. Studio takes the farthest drive from each track you tried against this run, up to three drives. Driving data stays in the browser until you request training or save a file. Switching opponents or reloading clears the in-memory set when a new session begins. The offline HTML offers **Save driving data** and can be played without Python. Training requires the local Studio or CLI.

PlayAgents builds a new policy and compares it with the original opponent. The learning curve counts examples seen, including repetitions. The original reinforcement learning curve counts simulator transitions. Compare the scores on the 128 evaluation tracks, since the two budgets have different meanings. **Run files** includes the demonstrations used, model, report and playable replay. With the export extra installed it also includes ONNX. Behavior cloning runs for 16 passes over the dataset in Studio. It can be cancelled and retrained from the recordings.

## Use the CLI

For a saved drive, run

```sh
uv run --locked --extra export playagents imitate drive-ember.json --save learner.pt --onnx learner.onnx --replay learner.html
uv run --locked playagents eval learner.pt --game racing
```

Pass multiple files before `--save` to combine attempts. Open `learner.html` to race the student. A drive contains 128 track samples, the initial radius and 128 action pairs. PlayAgents replays them in the Python simulator to recover each observation from before its action. It reports recomputed distance, reward and off-road ticks for each input. It does not trust a recorded score. Only use trusted actor weights.

To see how coverage changes learning, train a teacher first. Then give the student 16 teacher drives.

```sh
uv run --locked playagents train --game racing --envs 64 --seed 2 --updates 40 --save teacher.pt
uv run --locked playagents imitate --teacher teacher.pt --tracks 16 --save student.pt --replay student.html
```

## Other games

`pa.imitate` fits a fresh policy from your own observation and action arrays. It supports built-in games and compatible custom environments. It reads the game dimensions and control type without resetting the game or stepping it. Only the inference policy is learned. A saved actor can be evaluated or exported. It does not contain optimizer, replay or environment state.

```python
import playagents as pa
from playagents.drives import read_drive

game = pa.make("racing", num_envs=1)
states, actions, score = read_drive("drive-ember.json")
actor = pa.imitate(game, states, actions, epochs=16, seed=0)
print(score, pa.evaluate(actor, "racing"))
```

Supply finite observations of shape (N, features) aligned with the actions chosen from those observations. Discrete targets are N integer indices. Optional boolean `action_mask` has shape (N, actions) and True marks a blocked choice. Training uses cross-entropy. Continuous targets have shape (N, controls) and values in [-1, 1]. Training minimizes mean squared error on deterministic actions. The callback receives the epoch number, model and average training loss. Defaults use Adam, 128 examples per minibatch, 16 epochs and a learning rate of 0.003.

## What the student learns

A single lap covers a narrow set of states. Early steering mistakes can take the student into situations that never appeared in the demonstration. Try several distinct tracks and recovery maneuvers. Human data varies considerably. Even perfect action matching on training examples cannot guarantee good driving on unseen roads.

The [matched study](benchmarks/imitation-m5.json) trains an SAC teacher and records 32 drives. Each smaller dataset takes the first tracks from the same rollout. Each student trains for 16 epochs. Larger datasets therefore also get more optimization steps. Seeds 0 through 4 are each evaluated on the same 128 held-out tracks. The teacher averaged 1.779 laps with zero off-road ticks.

| Teacher drives | Unique examples | Mean laps | Off-road ticks |
|---:|---:|---:|---:|
| 1 | 128 | 0.911 | 58.50% |
| 4 | 512 | 1.762 | 3.58% |
| 16 | 2,048 | 1.780 | 0.00% |
| 32 | 4,096 | 1.779 | 0.00% |

Rebuild with `uv run --locked python examples/benchmark_imitation.py`. The study uses teacher-generated controls. It does not predict the score of an individual keyboard recording.
