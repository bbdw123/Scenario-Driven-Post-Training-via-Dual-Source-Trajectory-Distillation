# VAD training strategy

VAD-specific model hooks live here. Training policy, split rules, acceptance
gates, and checkpoint provenance are shared under `src/onsite_common` so both
algorithm owners use the same strategy while retaining separate adapters.
