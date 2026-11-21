# Shared OnSite code

src/onsite_common owns CARLA collection, immutable raw writing, experiment identity,
routes, resource limits, seeds, Teacher v4, official evaluation, shared post-training
contracts and checkpoint lineage. Model-native forward, losses and control mapping remain
in each model package.

The active B-round training path is posttraining/v1/pool.py for round admission,
posttraining/v1/data_preparation/ for frozen mixed-role samples,
posttraining/v1/trainer.py for masked planning regression with explicit M0 anchor
retention, and posttraining/engine/checkpoints.py for full-weight lineage. The public
command is scripts/onsite.sh posttraining.

The current strategy is cached_planning_regression_v1: executed Teacher takeover
commands provide correction targets and native M0 planner captures provide retention
targets. Sample roles are explicit and cannot be inferred from proxy scores or candidate
directories. Categorical preference/SimPO, old replay-category samplers, alpha/beta
distillation and prototype optimizer loops are historical Git entries only; they are not
active modules or configuration keys.
