"""Run the original cached trainer with an optional, hash-bound subset of training rows."""
from __future__ import annotations

import argparse
from contextlib import ExitStack, contextmanager
from dataclasses import fields, replace
import hashlib
import importlib
import json
from pathlib import Path
import sys

import numpy as np


def _digest(payload):
    return hashlib.sha256(payload).hexdigest()


def _verify_native_binding(selection, manifest, path, prefix):
    frozen_manifest = path.read_bytes()
    if json.loads(frozen_manifest) != manifest:
        raise ValueError("native dataset manifest changed during load: " + str(path))
    actual = {
        "manifest_sha256": _digest(frozen_manifest),
        "index_sha256": manifest["index"]["sha256"],
        "arrays_sha256": manifest["arrays"]["sha256"],
    }
    for field, digest in actual.items():
        if selection.get(prefix + field) != digest:
            raise ValueError("selection differs from the native trained data binding: " + prefix + field)


def _ordered_indices(value, role, limit):
    if (not isinstance(value, list) or any(type(row) is not int for row in value)
            or value != sorted(set(value)) or any(row < 0 or row >= limit for row in value)):
        raise ValueError(role + " must contain unique in-range indices in native dataset order")
    return np.asarray(value, dtype=np.int64)


def _slice_native(data, rows):
    size = len(data.features)
    if np.array_equal(rows, np.arange(size)):
        return data
    sliced = {}
    for field in fields(data):
        value = getattr(data, field.name)
        if isinstance(value, np.ndarray):
            if value.ndim < 1 or len(value) != size:
                raise ValueError("unexpected native row-array dimension: " + field.name)
            sliced[field.name] = value[rows]
    subset = replace(data, **sliced)
    subset.validate()
    return subset


def apply_selection(data, manifest, manifest_path, selection_path, *, model, retention=None,
                    retention_manifest=None, retention_manifest_path=None, route_weights=None):
    """Select row-aligned arrays after the original native loader has verified them.

    UniAD C/R indices share one native dataset index. For a separate VAD pool, R
    indices are offset by the corrective dataset length.
    """
    selection_path = Path(selection_path).resolve(strict=True)
    frozen_selection = selection_path.read_bytes()
    selection = json.loads(frozen_selection)
    if (selection.get("schema_version") != "distillation_selection_v1"
            or selection.get("model") != model
            or type(selection.get("round_index")) is not int
            or selection["round_index"] != manifest["training_round_index"]):
        raise ValueError("selection schema, student model or training round does not match")
    _verify_native_binding(selection, manifest, Path(manifest_path), "native_")
    native_count = len(data.features)
    retention_count = 0 if retention is None else len(retention.features)
    source_count = native_count + retention_count
    if type(selection.get("source_count")) is not int or selection["source_count"] != source_count:
        raise ValueError("selection source count differs from validated native dataset")
    if retention is not None:
        if retention_manifest is None or retention_manifest_path is None:
            raise ValueError("separate native retention requires its source manifest")
        _verify_native_binding(selection, retention_manifest, Path(retention_manifest_path), "retention_")
    elif any(selection.get("retention_" + field + "_sha256") is not None
             for field in ("manifest", "index", "arrays")):
        raise ValueError("selection requires a separate native retention dataset")
    c_rows = _ordered_indices(selection.get("C_selected"), "C_selected", source_count)
    r_rows = _ordered_indices(selection.get("R_selected"), "R_selected", source_count)
    for role, rows in (("C", c_rows), ("R", r_rows)):
        reported_count = selection.get(role + "_count", len(rows))
        if type(reported_count) is not int or reported_count != len(rows):
            raise ValueError(role + " count differs from its selected indices")
    roles = getattr(data, "sample_roles", None)
    if retention is not None:
        if np.any(c_rows >= native_count) or np.any(r_rows < native_count):
            raise ValueError("selection mixes the separate VAD corrective and retention roles")
        if retention_count and not len(r_rows):
            raise ValueError("separate VAD retention requires at least one selected R row")
        if roles is not None and np.any(roles != "teacher_takeover"):
            raise ValueError("a split corrective dataset cannot contain combined anchor rows")
        native_rows = c_rows
        selected_retention = _slice_native(retention, r_rows - native_count)
    else:
        if roles is None:
            if len(r_rows):
                raise ValueError("R selection requires explicit M0 anchor rows")
        elif (np.any(roles[c_rows] != "teacher_takeover")
              or np.any(roles[r_rows] != "m0_anchor")):
            raise ValueError("selection indices do not match native C/R roles")
        native_rows = np.sort(np.concatenate([c_rows, r_rows]))
        selected_retention = None
    if not len(c_rows) or not np.any(data.current_mask[c_rows]):
        raise ValueError("selection must keep a native corrective row from the current round")
    if route_weights:
        native_routes = getattr(data, "route_ids", None)
        if native_routes is None:
            raise ValueError("configured native route weights require explicit native route IDs")
        absent = set(route_weights) - set(native_routes[native_rows].tolist())
        if absent:
            raise ValueError("selection removed configured native weighted routes: " + ", ".join(sorted(absent)))
    selected_data = _slice_native(data, native_rows)
    receipt = {
        "schema_version": "distillation_selection_training_receipt_v1",
        "selection_path": str(selection_path),
        "selection_sha256": _digest(frozen_selection),
        "bridge_sha256": _digest(Path(__file__).read_bytes()),
        "model": model,
        "round_index": selection["round_index"],
        "source_count": source_count,
        "selected_corrective_count": len(c_rows),
        "selected_retention_count": len(r_rows),
        "selection_changes_rows": len(c_rows) + len(r_rows) != source_count,
    }
    return selected_data, selected_retention, receipt


@contextmanager
def _temporary_attribute(obj, name, value):
    original = getattr(obj, name)
    setattr(obj, name, value)
    try:
        yield
    finally:
        setattr(obj, name, original)


def run_native(project_root, model, selection_path, native_args, *, check_only=False):
    """Scope all overrides to the explicit training invocation and its validated loads."""
    if model not in ("uniad", "vad"):
        raise ValueError("unsupported native student model")
    project_root = Path(project_root).resolve(strict=True)
    selection_path = Path(selection_path).resolve(strict=True)
    module_name = "src.onsite_" + model + ".training.posttraining_v1"
    bridge_command = [sys.executable, "-B", str(Path(__file__).resolve()),
                      "--project-root", str(project_root), "--model", model,
                      "--selection", str(selection_path)]
    if check_only:
        bridge_command.append("--check-only")
    bridge_command.extend(["--"] + native_args)
    sys.path.insert(0, str(project_root))
    try:
        native = importlib.import_module(module_name)
        Path(native.__file__).resolve().relative_to(project_root)
        parsed = native.parser().parse_args(native_args)
        if parsed.mode != "train" or parsed.dry_run:
            raise ValueError("selection bridge accepts native --mode train only; use --check-only for validation")
        if any(getattr(parsed, option, None) for option in
               ("planning_cache", "planning_cumulative", "planning_subset")):
            raise ValueError("selection requires row bindings for the native planning view before it can be used")
        pipeline = importlib.import_module("src.onsite_common.posttraining.v1.pipeline")
        Path(pipeline.__file__).resolve().relative_to(project_root)
        seeds = importlib.import_module("src.onsite_common.experiments.seeds")
        seed_original = seeds.require_interpreter_hash_seed
        load_original = pipeline.load_dataset
        write_original = pipeline.write_json
        training_pool = getattr(parsed, "training_pool", None)
        provenance = {}

        def filtered_load(path, adapter, config, *args, **kwargs):
            data, manifest = load_original(path, adapter, config, *args, **kwargs)
            data, _, receipt = apply_selection(
                data, manifest, path, selection_path, model=model,
                route_weights=config.imitation.get("route_weights", {}))
            provenance.update(receipt)
            return data, manifest

        def write_training_provenance(path, data, *args, **kwargs):
            if Path(path).name == "resolved_config.json" and "dataset_manifest" in data:
                if not provenance:
                    raise RuntimeError("native training did not apply the bound selection")
                data = dict(data, data_selection=provenance.copy())
            return write_original(path, data, *args, **kwargs)

        def check_train(project, adapter, dataset, run_id, seed, device, **kwargs):
            if training_pool:
                producers = kwargs.get("retention_producers")
                extra = () if producers is None else (producers,)
                retention_module.load_training_pool(training_pool, adapter, project.training, *extra)
            else:
                load_kwargs = {key: kwargs[key] for key in ("allow_frozen_upstream",) if key in kwargs}
                pipeline.load_dataset(dataset, adapter, project.training, **load_kwargs)
            return dict(provenance, status="NATIVE_SELECTION_VALIDATED", optimizer_steps=0)

        with ExitStack() as stack:
            stack.enter_context(_temporary_attribute(
                seeds, "require_interpreter_hash_seed", lambda manifest, _: seed_original(manifest, bridge_command)))
            stack.enter_context(_temporary_attribute(sys, "argv", [native.__file__] + native_args))
            stack.enter_context(_temporary_attribute(pipeline, "load_dataset", filtered_load))
            stack.enter_context(_temporary_attribute(pipeline, "write_json", write_training_provenance))
            if training_pool:
                retention_module = importlib.import_module(
                    "src.onsite_common.posttraining.v1.data_preparation.retention")
                pool_original = retention_module.load_training_pool

                def filtered_pool(path, adapter, config, *args, **kwargs):
                    pool_path = Path(path).resolve(strict=True)
                    pool = json.loads(pool_path.read_bytes())
                    if "retention" not in pool.get("datasets", {}):
                        raise ValueError("selection requires a row binding for each native retention group")
                    retention_path = pool_path.parent / pool["datasets"]["retention"]["manifest"]
                    data, manifest, retention, retention_manifest, corrective_path = pool_original(
                        path, adapter, config, *args, **kwargs)
                    data, retention, receipt = apply_selection(
                        data, manifest, corrective_path, selection_path, model=model,
                        retention=retention, retention_manifest=retention_manifest,
                        retention_manifest_path=retention_path)
                    provenance.update(receipt)
                    return data, manifest, retention, retention_manifest, corrective_path

                stack.enter_context(_temporary_attribute(retention_module, "load_training_pool", filtered_pool))
            if check_only:
                stack.enter_context(_temporary_attribute(pipeline, "train", check_train))
            status = native.main()
            if not provenance:
                raise RuntimeError("native training entry did not load the bound selection")
            return status
    finally:
        sys.path.remove(str(project_root))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--model", choices=("uniad", "vad"), required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--check-only", action="store_true",
                        help="exercise original native data validation and selection without training")
    parser.add_argument("native_args", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if not args.native_args or args.native_args[0] != "--":
        parser.error("pass the original native training options after --")
    return run_native(args.project_root, args.model, args.selection, args.native_args[1:],
                      check_only=args.check_only)


if __name__ == "__main__":
    raise SystemExit(main())
