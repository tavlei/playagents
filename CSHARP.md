# Run a policy in C#

Use the **C# kit** link in a completed Studio experiment. You can also generate the ZIP from a trusted actor or training checkpoint.

```sh
uv run --locked playagents train --game racing --envs 64 --updates 40 --save driver.pt
uv run --locked playagents export driver.pt Driver.zip --game racing
```

In Python, call `pa.export_csharp(actor, game, "Driver.zip")` after training or loading a policy. For a Unity player, add `--csharp Driver.zip` to the [player command](UNITY.md). The kit exporter uses the same deterministic actor as evaluation. You can run the resulting model without Python, ONNX Runtime, a network connection or an extra Unity package.

## Contents

Extract the trusted ZIP. Add **PortableActor.cs** to the game once. Each policy has its own **policy.bytes**, a **policy.json** file with dimensions and a small test vector, a README and an Apache 2.0 license. Rename each weights file to distinguish your policies. In Unity, import the .bytes file as a TextAsset. For other .NET projects pass the result of `File.ReadAllBytes(path)` to the constructor.

```csharp
using PlayAgents;
using UnityEngine;

public sealed class Driver : MonoBehaviour
{
    [SerializeField] TextAsset weights;
    PortableActor actor;
    float[] controls;

    void Awake()
    {
        actor = new PortableActor(weights.bytes);
        controls = new float[actor.Actions];
    }

    public void Decide(float[] observation, out float steering, out float throttle)
    {
        actor.Predict(observation, controls);
        steering = controls[0];
        throttle = controls[1];
    }
}
```

This snippet assumes a two-control Racing policy. Call `Decide` from your own decision loop. Match the observation order, units and decision cadence used during training. In Racing the seven values are normalized distance from the road center, speed, drift, three lookahead differences and remaining time. See [Racing.observe](src/playagents/racing.py) for exact scales. For a Gymnasium Box, rescale outputs from [-1, 1] to the original control ranges.

## Discrete games

Allocate one integer per branch and call `actor.DecideDiscrete(observations, choices, blocked)`. The method fills `choices` and returns the corresponding flat action ID. Pass null or omit the mask when all choices are legal. A non-null mask must have `actor.MaskLength` entries. Concatenate the branches in order with true for forbidden choices. The last branch varies fastest. Add any nonzero action offset used by the game after inference. For raw logits, pass a buffer of length `actor.Actions` to `Predict`.

The runtime reuses internal buffers. Keep one actor per concurrent caller. Reuse input and output arrays. Each call evaluates one agent. The loader validates the version, dimensions, action product, payload length and finite weights before accepting the policy. The kit covers the three-layer feedforward actors used by PlayAgents. It contains no optimizer, value head or stochastic sampling.

## Reproduce the player check

With the .NET 10 SDK and the [prebuilt example player](UNITY.md#reproduce-the-examples-on-macos), first create `basic.pt` and `ball.pt` using the commands in the player guide. Then run

```sh
uv run --locked --extra unity python examples/verify_portable.py "$PLAYER" dist/player/basic.pt --scene Basic
uv run --locked --extra unity python examples/verify_portable.py "$PLAYER" dist/player/ball.pt --scene 3DBall
uv run --locked --extra unity playagents unity "$PLAYER" --scene WallJump --shared --updates 4 --time-scale 50 --steps 128 --save dist/player/wall.pt --csharp dist/player/Wall.zip
uv run --locked --extra unity python examples/verify_portable.py "$PLAYER" dist/player/wall.pt --scene WallJump --shared --steps 128
```

The harness exports the policy and compiles the extracted source for .NET Standard 2.1 and .NET 10. A .NET process reads observations and sends decisions back to the game via the Python transport. The harness checks every action against PyTorch before applying it.

| Scene | C# decisions | Result |
|---|---:|---|
| Basic | 256 | Every discrete action matched. Mean episode return was 0.93. |
| 3DBall | 3,072 | Maximum absolute difference below 0.0000002. No falls in 256 ticks. |
| WallJump | 3,072 | Every four-branch action matched. The short training run still had negative returns. |

The [local report](benchmarks/portable-m5.json) covers these player sessions on Apple Silicon. It establishes parity for the observed inputs only. Small floating-point differences can change close decisions on other models or platforms. The Unity MonoBehaviour example above and Editor-side execution have not been verified. The [Sentis example](unity/README.md) is a separate ONNX integration.
