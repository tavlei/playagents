# PlayAgents release candidate checklist

The release candidate is for local testing before public distribution. Keep the wheel, checksums, example checkpoints and test report locally. Experimental integrations must declare tested configurations and limits.

- [x] Consistent Python and CLI entry points for creating, training, evaluating, saving, loading and exporting actors. Preserve old checkpoints.
- [x] Continuous controls and SAC. Validate convergence and numerical stability on multiple seeds and a separate evaluation set.
- [x] Procedural Racing tracks with documented rules, metrics and random baseline.
- [ ] Interactive race view with live controls, model comparison and deterministic replay.
- [x] Optional Rust kernel, validated against the same Python transitions. Default install must work without Rust.
- [x] Reproducible simulation and end-to-end training benchmarks including hardware, budgets, quality and multiple seeds.
- [x] Extend Unity beyond Basic with another official player scene. Verify observations, actions, resets and measured performance. Keep unverified Editor features experimental.
- [ ] Local Studio with live progress, experiment controls, curves, saved models and matched replay. Test desktop and mobile interactions.
- [ ] README, quickstart, migration guide, architecture, benchmark methodology, demo media and contribution guide.
- [ ] Green CI, clean wheel installation, CLI and browser smoke checks, ONNX parity, clean checkout reproduction and a local RC bundle with manual test instructions.
