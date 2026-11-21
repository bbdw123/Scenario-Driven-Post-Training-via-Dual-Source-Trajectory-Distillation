#!/usr/bin/env bash
set -Eeuo pipefail

# One-command submission restore.  select_uniad_variant.sh verifies the
# immutable original_fp32 snapshots before replacing any runtime target.
ROOT=$(realpath "${1:?task root}")
exec bash "$ROOT/src/onsite_uniad/runtime/variants/select_uniad_variant.sh" "$ROOT" original_fp32
