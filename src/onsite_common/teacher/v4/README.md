# Teacher v4

`teacher_v4_multimodal` is a version-closed Teacher bundle. Its control snapshot,
shadow adapter, candidate generator, scorer, sidecar schema, and provenance all
use the v4 namespace. The control implementation is an independent copy of the
v3 control snapshot taken at the version-isolation boundary; identical behavior
is intentional, but imports and hashes are independent.

`TeacherV4Generator` produces the configured 6--12 candidates and
`TeacherV4Scorer` assigns the configured proxy components. The selected version
is allowed to produce training targets; calibration status is recorded as
experiment metadata and never changes the version contract or silently disables
training.

The fixed two-second takeover state machine is takeover.py in this bundle.
Every run records its effective thresholds in takeover_policy_v1.json; the
registry pins the source hash so a later Teacher version cannot silently reuse
a modified policy.
