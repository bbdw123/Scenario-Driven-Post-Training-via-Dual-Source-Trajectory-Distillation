# UniAD package

src/onsite_uniad/collection adapts UniAD online outputs and the Teacher shadow to the
shared immutable raw collector. src/onsite_uniad/workflows/stage1/collection/collect.sh
is the current B-round two-worker capture entry. src/onsite_uniad/training/posttraining_adapter.py
builds cached-feature six-point samples and updates only the original
planning_head.reg_branch; posttraining_v1.py is reached through
scripts/onsite.sh posttraining.

The active strategy uses two explicit sample roles: executed Teacher takeover commands for
correction and native M0 planning captures for retention. It trains only the planning
regression branch for the fixed configured budget and does not run a second UniAD
image/BEV forward during training. Tracking, motion, map and occupancy remain frozen until
their own native supervision and parity gates are available. Diagnostic candidates,
proxy scores and Teacher-assisted closed-loop scores never become formal targets by
renaming a field.

See docs/POSTTRAINING_PIPELINE_V1.md and docs/ARTIFACT_LAYOUT.md at the repository root.
