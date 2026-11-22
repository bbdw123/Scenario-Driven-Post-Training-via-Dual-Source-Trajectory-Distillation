# OnSite B2D M1 Framework

This private repository contains the source code and protocol definitions for scenario-aware privileged-teacher post-training of VAD and UniAD on B2D220.

## Included

- src/ shared collection, post-training, Teacher, data-contract, VAD and UniAD training code
- agents/ model adapters used by the B2D runtime
- protocol/ schemas, configs, B2D220 inventory and split manifests
- scripts/ native entrypoints and workflow helpers
- tests/ contract and regression tests
- docs/ training pipeline and the current B2D M1 experiment framework

## Excluded

Raw sensor episodes, camera data, model checkpoints, caches, full experiment logs, server state, private keys and external vendor trees are intentionally excluded. Obtain those through the project's approved storage and provenance manifests.

The B2D220 protocol uses a model-independent 3/1/1 split over 44 scenario families. Train, validation and frozen holdout route identities must be populated from the canonical inventory before collection.

## Training entrypoint

Use the native project workflow entrypoint after installing the pinned environment:

~~~bash
bash scripts/onsite.sh posttraining --mode pool-add --round-index 1 --episode EPISODE
bash scripts/onsite.sh posttraining --mode prepare --round-index 1 --dataset-id DATASET_ID
bash scripts/onsite.sh posttraining --mode train --round-index 1 --dataset-id DATASET_ID --run-id RUN_ID
~~~

The training scope updates the planning regression branch and keeps the rest of the model frozen. Raw episode admission and checkpoint promotion require the hashes and provenance specified in docs/POSTTRAINING_PIPELINE_V1.md.

## B2D220 training-pool admission

The B2D220 gate is isolated from the existing `competition_v1` pool logic. It
validates one native route against the frozen 220-route inventory, the native
single-route result, the raw manifest and the nine-candidate label audit.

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
