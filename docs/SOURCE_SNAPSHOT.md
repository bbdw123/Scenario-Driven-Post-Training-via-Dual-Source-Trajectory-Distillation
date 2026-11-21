# Repository scope

This repository is a source snapshot for the private B2D M1 experiment framework.

Source snapshots:
- Training and collection profile: reports/b2d-native-v004-20261117-r1/profile
- Protocol and tests baseline: .worktrees/vad-pipeline
- Experiment design: docs/B2D_M1_EXPERIMENT_FRAMEWORK_20261121.zh.md

Large or sensitive artifacts are excluded by design. Code that depends on CARLA, Bench2DriveZoo, official evaluator assets or model weights must resolve those dependencies from their pinned external manifests.
