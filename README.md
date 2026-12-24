# DualSourceDrive

**Scenario-Driven Post-Training of End-to-End Autonomous Driving Models via Dual-Source Trajectory Distillation**

DualSourceDrive pairs two forms of trajectory supervision. During a takeover,
the privileged teacher supplies a corrective trajectory. During an autonomous
reference rollout, the frozen base model (M0) supplies a trajectory to retain.
The two sources share a training pipeline, while closed-loop evaluation runs
the student alone.

This private repository contains the UniAD and VAD implementations and the
Bench2Drive experiment protocols. The paper focuses on UniAD. The presence of
a retention path in the code does not establish that a particular checkpoint
used retention samples. Check the dataset manifest and training configuration
for each run.

## Method and implementation

| Component | Where to start |
| --- | --- |
| Teacher intervention and control authority | [Teacher v4](src/onsite_common/teacher/v4/README.md) · [Collection protocol](docs/B2D220_DAGGER_ROUND_PROTOCOL_20261122.zh.md) |
| Correction and retention | [Trajectory losses](src/onsite_common/posttraining/v1/losses.py) · [Trainer](src/onsite_common/posttraining/v1/trainer.py) |
| Planning input reuse | [UniAD planning cache](src/onsite_uniad/training/planning_cache.py) · [Training configuration](protocol/configs/training.yaml) |
| Route allocation and evaluation | [B2D220 inventory](protocol/manifests/inventory/b2d220/b2d220_route_inventory_v1.json) · [Evaluation](src/onsite_common/evaluation/README.md) |
| Optional subset selection | [DDSS](docs/DDSS.zh.md) · [Selection configuration](protocol/configs/ddss.yaml) |

## Included

- src/ shared collection, post-training, Teacher, data-contract, VAD and UniAD training code
- agents/ model adapters used by the B2D runtime
- protocol/ schemas, configs, B2D220 inventory and split manifests
- scripts/ native entrypoints and workflow helpers
- tests/ contract and regression tests
- docs/ training pipeline and the current B2D M1 experiment framework

## Excluded

Raw sensor episodes, camera data, model checkpoints, caches, full experiment logs, server state, private keys and external vendor trees are intentionally excluded. Obtain those through the project's approved storage and provenance manifests.

The B2D220 protocol uses the official Bench2Drive v0.0.4 route XML as its only route source. The XML contains 220 unique routes and 42 observed scenario types. The canonical inventory applies a deterministic family-stratified allocation with global targets of 132 `train_seed`, 44 `iterative_validation` and 44 `frozen_holdout` routes. Train, validation and frozen holdout identities must be populated from this inventory before collection.

The Stage-1 B2D adapter preserves the final-submission `source=b` training identity and binds the official B2D XML through its route-source kind and SHA. The canonical `b2d220_train` route set is kept as an independent 220-route contract. Collection defaults to the final-material lightweight `compact` capture. `planner_replay` remains an explicit opt-in for training contracts that require native PlanningHead replay inputs.

## Training entrypoint

Use the native project workflow entrypoint after installing the pinned environment:

~~~bash
bash scripts/onsite.sh posttraining --mode pool-add --round-index 1 --episode EPISODE
bash scripts/onsite.sh posttraining --mode prepare --round-index 1 --dataset-id DATASET_ID
bash scripts/onsite.sh posttraining --mode train --round-index 1 --dataset-id DATASET_ID --run-id RUN_ID
~~~

The training scope updates the planning regression branch and keeps the rest of the model frozen. Raw episode admission and checkpoint promotion require the hashes and provenance specified in docs/POSTTRAINING_PIPELINE_V1.md.

The B2D post-training workflow follows the preserved OnSite DAgger contract. A
round starts from one frozen student checkpoint, collects new shadow takeovers
only on `train_seed`, admits each episode through the route and raw gates,
trains a new candidate, and validates it as a pure student on
`iterative_validation`. More epochs on an unchanged dataset do not create a
new DAgger round. The frozen holdout remains untouched until the final
checkpoint is sealed. See `docs/B2D220_DAGGER_ROUND_PROTOCOL_20261122.zh.md`
and `scripts/posttraining/b2d220_dagger_round.py`.

Round 1 combines autonomous M0 rollouts with real Teacher takeovers and a
separate M0 anchor pool. Teacher control is recorded only for difficult states
and never replaces the student route or the pure-student evaluation.

## B2D220 training-pool admission

The B2D220 gate is isolated from the existing `competition_v1` pool logic. It
validates one native route against the frozen 220-route inventory, the native
single-route result, the raw manifest and the nine-candidate label audit.

The public Bench2Drive v0.0.4 UniAD and VAD aggregate scores are registered as
the M0 baseline in `protocol/manifests/baselines/b2d220_public_m0_baseline_v1.json`.
The project does not replace this public baseline with a local rerun.

```bash
python scripts/posttraining/b2d220_pool_admission.py \
  --result-json PATH/route_result.json \
  --inventory protocol/manifests/inventory/b2d220/b2d220_route_inventory_v1.json \
  --raw-manifest PATH/raw_manifest.json \
  --label-audit PATH/label_audit.json \
  --min-route-score 70
```

Only `train_seed` routes can be admitted. Validation and frozen-holdout routes
remain evaluation-only even when their score is high. The module does not
modify `src/onsite_common/posttraining/v1/pool.py`, the official evaluator,
CARLA, route XML or model weights.

## Dual-Distillation Subset Selection (DDSS)

[DDSS](docs/DDSS.zh.md) selects supervision rows from validated, frozen corrective and M0 retention pools. The optional native-training bridge verifies the source dataset hashes before applying the selected indices.
