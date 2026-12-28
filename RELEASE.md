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

## 0.3.0rc1 local test handoff

Code revision 25e790a passed the Linux CI matrix and all 46 tests on the development Mac from a fresh clone. Both wheel builds produced SHA-256 `9da5048fe660d594ca05b6c52f5206848153030b41872ee1ba61d875847a7cff`. The installed wheel trained and exported Racing, and the extracted macOS test bundle launched the dashboard. Chrome checks covered desktop and a 390-pixel viewport. No external distribution was published.

Before a stable public release, verify the unsigned installer workflow on another machine, review dependency compatibility, and test intended target platforms. The Unity Editor sample is experimental. Only prebuilt Basic and 3DBall players were validated.
