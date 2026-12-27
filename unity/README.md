# Catch in Unity 6

Experimental inference sample targeting Unity 6000.3.26f1 with Inference Engine 2.6.1. Python parity is covered by CI. Editor compilation and execution still need verification in a licensed Unity installation.

## Train on the shared C# rules

With the .NET 10 SDK and uv installed, run from the repository root

```sh
uv run --locked --extra export python examples/train_csharp.py
```

The .NET host compiles [CatchRules.cs](Assets/PlayAgents/CatchRules.cs) directly from the Unity project. PPO receives observations and rewards from 128 batched C# games over local pipes. Seed 0 and 40 updates give 163,840 transitions. The script replaces its own outputs in `dist/csharp/`. It runs ONNX Runtime on every starting pair in C#, checks all 648 actions against PyTorch and compares the final score with Python Catch.

To use that actor in the editor, copy `dist/csharp/Catch.onnx` to `unity/Assets/PlayAgents/Resources/Catch.onnx`. The standalone host exercises the game rules only. Unity physics, scene lifecycle, Sentis inference and ML-Agents communication require separate testing. Random resets use the host's own generator.

## Train on Python Catch

Alternatively, train the default PPO agent and export its actor before opening the project.

```sh
uv run --extra export playagents train --save catch.pt
uv run --extra export playagents export catch.pt unity/Assets/PlayAgents/Resources/Catch.onnx
```

Open the `unity` folder in Unity Hub, let packages resolve and press Play in an empty scene. The sample creates a demo object after scene load. Pause or resume with the on-screen button. This is a standalone demonstration. Importing the entire folder into another game would automatically start the demo there too.

To check all 81 starting positions, close the project and run the following from the repository root with UNITY set to the editor executable.

```sh
"$UNITY" -batchmode -nographics -quit -projectPath "$PWD/unity" \
  -executeMethod PlayAgents.VerifyCatch.Run -logFile -
```

The reference checkpoint should report 81/81. The check throws on a miss. For the Python recipe compare with `uv run playagents eval catch.pt`. The score printed by export is the PyTorch reference score.

## Model contract

One float32 row named `observations` maps to one row named `logits`. Take the lowest index with the greatest value. Catch uses three features and three actions. The features are paddle column divided by eight, signed displacement to target divided by eight and ticks remaining divided by eight. Actions move left, stay or move right. The player moves before testing the terminal catch at tick eight.

The CLI also supports `export --game pursuit` for a 7-input, 9-action network. This scene only consumes Catch models. Neither graph contains a value head or Unity ML-Agents metadata. Use a direct inference worker. Behavior Parameters and training inside Unity are not supported yet.
