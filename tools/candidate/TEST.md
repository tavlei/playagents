# PlayAgents local test

Unzip the complete directory before starting. Open **Racing.html** for the 16-second time trial. Choose **Race the agent**. The blue car is yours. Hold **Left** to steer outward, **Right** to steer inward and **Down** to brake. Use **P** to pause. Try the different tracks and download a drive after the finish. **Playground.html** lets you move a beacon while three policies chase it. The standalone HTML files run offline.

## Studio

Install [uv](https://docs.astral.sh/uv/). Choose **Start.command** on macOS, **Start.cmd** on Windows or `sh Start.command` on Linux. The first launch can download Python 3.12 and dependencies into a private environment. Keep the terminal open. Use the printed loopback address if your browser does not open. Press Ctrl+C to stop.

1. Finish a race and train on your best drive. Check the new model against its parent on the same course. A single demonstration often generalizes poorly.
2. Start a new SAC run with 64 cars and 80 blocks. Pause training, then continue for 20 more blocks as a separate run. Verify both runs are available.
3. In Pursuit or Formation train PPO and A2C with the same seed. Compare traces and learning curves.
4. Download the actor, C# kit, checkpoint and offline replay from a completed RL experiment. Restart Studio and check the run history. Behavior cloning keeps the demonstrations in place of a resumable checkpoint.

This local test candidate includes the wheel, source distribution, examples and checksums. Check **SHA256SUMS** before changing any runs. Use only trusted actors, checkpoints and executables. Prebuilt Unity players are separate downloads. Editor-side inference remains experimental.

[Guide](https://github.com/tavlei/playagents/blob/main/GUIDE.md) · [Custom games](https://github.com/tavlei/playagents/blob/main/CUSTOM.md) · [Unity](https://github.com/tavlei/playagents/blob/main/UNITY.md) · [Imitation](https://github.com/tavlei/playagents/blob/main/IMITATION.md)
