# PlayAgents release candidate checklist

The release candidate is for local testing before public distribution. Keep the wheel, checksums, example checkpoints and test report locally. Experimental integrations must declare tested configurations and limits.

- [x] Consistent Python and CLI entry points for creating, training, evaluating, saving, loading and exporting actors. Preserve old checkpoints.
- [x] Continuous controls and SAC. Validate convergence and numerical stability on multiple seeds and a separate evaluation set.
- [x] Procedural Racing tracks with documented rules, metrics and random baseline.
- [x] Interactive race view with live controls, model comparison and deterministic replay.
- [x] Optional Rust kernel, validated against the same Python transitions. Default install must work without Rust.
- [x] Reproducible simulation and end-to-end training benchmarks including hardware, budgets, quality and multiple seeds.
- [x] Extend Unity beyond Basic with another official player scene. Verify observations, actions, resets and measured performance. Keep unverified Editor features experimental.
- [x] Local Studio with live progress, experiment controls, curves, saved models and matched replay. Test desktop and mobile interactions.
- [x] README, quickstart, migration guide, architecture, benchmark methodology, demo media and contribution guide.
- [x] Green CI, clean wheel installation, CLI and browser smoke checks, ONNX parity, clean checkout reproduction and a local RC bundle with manual test instructions.

## 0.3.0rc2

Changes since the first candidate include resumable built-in training, a four-game Studio, time trials, behavior cloning, Gymnasium, direct ML-Agents player support and [standalone C# actors](CSHARP.md). The Python wheel targets 3.11–3.13. The test archive uses Python 3.12 with a pinned local runtime. It uses CPU PyTorch and includes no Unity player.

### Local build

From a clean checkout with uv, use an empty output directory under `dist/`.

```sh
uv run --locked --all-extras ruff check
uv run --locked --all-extras ruff format --check
uv run --locked --all-extras pytest -q
uv run --locked --all-extras python tools/verify_wheel.py
uv run --locked --all-extras --with playwright==1.66.1 python tools/verify_studio.py
uv run --locked --all-extras python tools/build_candidate.py --out dist/candidate
uv run --locked --all-extras python tools/verify_candidate.py dist/candidate
```

The builder creates a source distribution, wheel and standalone test archive. It resolves the runtime against the project's pinned dependencies, installs the wheel outside the checkout, trains four examples, checks their weights and ONNX outputs, then writes the archive with checksums. The verifier executes trusted local launchers in an isolated folder with an offline uv cache, checks the installed version and saved runs, verifies session reuse and restarts the server. First-time testers need internet for uncached dependencies. Archive checksums vary with generated run IDs and timings.

The CI matrix runs the wheel and archive checks on Linux, macOS and Windows. The Linux browser test covers live training, a keyboard and touch time trial, delayed network responses, cloning, pausing, forking, cancellation, artifact downloads and offline play. Unity player training is a separate [local integration](UNITY.md). The Editor sample remains experimental. These tools do not create a tag or upload a release.

## 0.3.0rc1 local test handoff

Code revision 25e790a passed the Linux CI matrix and all 46 tests on the development Mac from a fresh clone. Both wheel builds produced SHA-256 `9da5048fe660d594ca05b6c52f5206848153030b41872ee1ba61d875847a7cff`. The installed wheel trained and exported Racing, and the extracted macOS test bundle launched the dashboard. Chrome checks covered desktop and a 390-pixel viewport. No external distribution was published.

RC1 covered the prebuilt Basic and 3DBall players. Newer player checks are in the [direct bridge report](UNITY.md#local-results).
