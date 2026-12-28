# Connect your own game

PlayAgents accepts a batch of games with fixed-size observations and actions. Try the optional Gymnasium bridge for an existing environment, or implement two methods for a vectorized simulation.

## Run a Gymnasium game

From the checkout with uv, run

```sh
uv run --locked --extra gym playagents gym CartPole-v1 --check-only
uv run --locked --extra gym playagents gym CartPole-v1 --envs 32 --updates 200 --select-every 25 --save pole.pt
uv run --locked --extra gym playagents gym CartPole-v1 --load pole.pt
uv run --locked --extra gym playagents gym Pendulum-v1 --envs 4 --updates 256 --save motor.pt
```

Each command emits JSON. Check the observation count, action count and simulated episodes first. A short probe can finish with zero completed episodes. The training command measures the random baseline and the trained actor on 16 episodes, two in each of eight evaluation lanes. The random policy uses seed 7. Each evaluation starts by resetting the evaluation environments to seeds 1700 through 1707. Set `--eval-seed`, `--episodes`, `--eval-envs` or `--max-steps` for your game. The last option bounds the number of ticks per requested episode per lane. A timeout of the evaluator raises an error instead of reporting a partial score.

Use a registered Gymnasium ID or a callable that builds a fresh single environment. Only run trusted environment code. Install any dependencies specific to your game separately. This adapter steps the lanes sequentially in the Python process. For high throughput implement a batched simulation directly.

```python
import playagents as pa

with (
    pa.from_gym("CartPole-v1", num_envs=32, seed=0) as train,
    pa.from_gym("CartPole-v1", num_envs=4, seed=10000) as val,
):
    print(pa.check_game(train))
    selector = pa.PolicySelector(val, every=25)
    final = pa.train(train, updates=200, seed=0, callback=selector)
    selected = selector.finish(200 * 32, final)
    print(selector.best)
    pa.save(selected, "pole.pt")

with pa.from_gym("CartPole-v1", num_envs=8, seed=1700) as test:
    actor = pa.load("pole.pt", test)
    print(pa.evaluate(actor, test, episodes_per_lane=2))
```

The selector is optional. It copies a candidate every 25 blocks in this example and includes the final candidate even if the interval does not divide the budget. It keeps the earliest model with the highest mean return. Supply a separate validation game with reproducible resets. Keep evaluation episodes separate from both training and validation. The CLI option `--select-every` uses four validation lanes starting at `--validation-seed` (10000 by default) and checks for overlapping lane seed ranges. With selection enabled, `actor` and `--save` refer to the chosen model. The report includes `last`, the validation history and validation time. Validation adds simulation cost.

## Bridge conventions

- A full reset seeds lane i with `seed + i`. An episode reset continues that lane's random stream. Let the adapter handle resets. Avoid Gymnasium autoreset wrappers.
- Observations use Gymnasium's flattening order, including one-hot encoding for discrete observations. Use fixed-size, finite inputs. The networks are small MLPs. They have no vision encoder.
- Discrete actions use PPO or A2C. Offsets from `Discrete(start=...)` are applied automatically. To read legal actions from `info["action_mask"]`, pass `mask_key="action_mask"` in Python. A one in this **Gymnasium** field means valid. The bridge converts it to the blocked-action convention below.
- Continuous actions use SAC. Only finite floating-point Box bounds with positive ranges are supported. The adapter rescales the actor's normalized output into each control range. `game.controls(batch)` exposes the conversion. MultiDiscrete, hybrid actions and variable-sized inputs need a wrapper.
- `terminated` ends a return. `truncated` also ends an episode, but bootstraps from the final observation. If both flags are true the terminal takes precedence.
- Actor weights can be saved and loaded with a compatible game instance. They do not include preprocessing, environment state or an observation schema. Keep the original game and wrappers. Inference exports emit logits or normalized controls. Apply any masks, offsets or scaling outside the ONNX graph. Full training resume currently covers built-in games only.

## Implement the batch interface

Use [Catch](src/playagents/game.py) as a small runnable example. No registration is needed. Give each instance positive integer attributes `size` (N lanes), `features` (F inputs) and `actions` (A choices or controls).

| Operation | Contract |
|---|---|
| `reset()` | Return a fresh finite float32 NumPy array of shape (N, F). |
| `step(actions)` | Receive N integer indices starting at zero. For continuous games set `continuous = True` and accept float32 controls of shape (N, A) in [-1, 1]. |
| Step result | Return fresh observations, float32 rewards of shape (N,) and boolean done flags of shape (N,). Reset finished lanes before returning observations. |
| `action_mask` | Optional boolean (N, A) matrix for the current discrete decision. **True blocks an action.** Leave at least one legal choice per lane. Pass the mask to `actor.act(obs, action_mask=game.action_mask)` for manual inference. |
| `truncated`, `final_obs` | Optional boolean (N,) subset of done and float32 (N, F) observations from immediately before the reset. Supply both after an externally interrupted episode. |

The collector may retain arrays for an entire rollout. Never mutate an earlier result or the supplied actions. Run `pa.check_game(game, steps=128)` before training. It simulates legal random controls, checks shapes, types, finiteness, buffer reuse and masks, then resets the game. Test rare boundaries separately. Pass the instance to `pa.train` and a fresh evaluation instance to `pa.evaluate`. String game names use the built-in benchmark metrics.

## Measurements on Apple M5

Run `uv run --locked --extra gym python examples/benchmark_gym.py` to rebuild the [report](benchmarks/gym-m5.json). The script launches new Python processes and checks that the saved weights reproduce the actor scores. Values below are means across training seeds with 16 evaluation episodes per model. A higher return is better in both games.

| Game | Policy | Seeds | Training transitions per seed | Random | Final actor | Validation choice |
|---|---|---:|---:|---:|---:|---:|
| CartPole-v1 | PPO | 10 | 204,800 | 32.31 | 289.10 | 397.32 |
| Pendulum-v1 | SAC | 3 | 32,768 | -1264.60 | -167.31 | — |

CartPole uses four validation episodes every 25 blocks. Across seeds 0 to 900 in steps of 100, selection improved six runs, tied three and reduced one. The selected returns ranged from 187.38 to 500.00. The first five training seeds were also used when exploring this setting. Treat this as a reproducible example with additional validation cost. Results depend on the task and seeds.
