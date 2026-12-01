"""Project a frozen native dataset into a small, read-only selection input."""

import argparse
import hashlib
import json
import sys
import tarfile
import tempfile
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


INVENTORY_SHA = "87281f1f7c01579e8917aaf3d20b8d867fa4712686a0096a0604a7dc754ae8e8"
ROUTE_XML_SHA = "885debbc3d87f14351b521d8da0dc9d25fcee1f0d926ed1c92cc9ff62504ca45"
ROLES = {"teacher_takeover", "m0_anchor"}


def sha256(path):
    with path.open("rb") as stream:
        value = hashlib.sha256()
        for block in iter(lambda: stream.read(2**20), b""):
            value.update(block)
    return value.hexdigest()


def verified(path, digest):
    if not digest or sha256(path) != digest:
        raise ValueError("missing or mismatched SHA-256: " + str(path))
    return path


def inventory_routes(path):
    verified(path, INVENTORY_SHA)
    inventory = json.loads(path.read_text(encoding="utf-8"))
    if inventory["source"]["xml_sha256"] != ROUTE_XML_SHA:
        raise ValueError("unexpected official route XML")
    pairs = [(str(row["route_id"]), row["split"], family["family"])
             for family in inventory["families"] for row in family["assignments"]]
    if (len({row[0] for row in pairs}) != len(pairs)
            or Counter(row[1] for row in pairs) != {
                "train_seed": 132, "iterative_validation": 44, "frozen_holdout": 44}):
        raise ValueError("invalid frozen route split")
    return {route: (split, family) for route, split, family in pairs}


def native_member(path, attachment):
    member = (path.parent / attachment["path"]).resolve()
    member.relative_to(path.parent.resolve())
    return verified(member, attachment["sha256"])


def trajectory_loss(m0, target, mask):
    if (m0.shape != target.shape or target.shape[1:] != (6, 2)
            or mask.shape != target.shape[:2] or mask.dtype != np.bool_
            or not mask.any(axis=1).all()
            or not np.isfinite(target).all() or not np.isfinite(m0).all()):
        raise ValueError("invalid six-point trajectory or mask")
    delta = m0.astype(np.float64) - target.astype(np.float64)
    squared = np.sum(delta**2, axis=2)
    return np.sum(np.where(mask, squared, 0.0), axis=1) / (2 * mask.sum(axis=1))


def state_number(state, key):
    value = state.get(key)
    return float(value) if value is not None and np.isfinite(value) else np.nan


def vector_feature(state, key):
    value = state.get(key)
    if not isinstance(value, list) or len(value) != 3 or any(x is None for x in value):
        return np.nan
    result = float(np.linalg.norm(value))
    return result if np.isfinite(result) else np.nan


def episode_rows(source, model, m0_sha, relocated_episode=None):
    episode = relocated_episode or Path(source["episode"]).resolve(strict=True)
    hashes = source["input_sha256"]
    metadata = json.loads(verified(episode / "episode.json", hashes.get("episode.json")).read_text(encoding="utf-8"))
    raw = json.loads(verified(episode / "manifest.json", hashes.get("manifest.json")).read_text(encoding="utf-8"))
    identity = metadata["identity"]
    student = metadata["student"]
    role = source["sample_role"]
    if (raw.get("status") != "complete" or identity["episode_id"] != source["episode_id"]
            or str(identity["route_id"]) != str(source["route_id"])
            or student["model_name"] != model or student != source["feature_checkpoint"]
            or metadata["run_identity"]["model"] != model or role not in ROLES
            or metadata["control_authority"] != ("student" if role == "m0_anchor" else role)):
        raise ValueError("episode identity or control authority mismatch: " + str(episode))
    if role == "m0_anchor" and (identity.get("episode_role") != "anchor"
                               or student["checkpoint_sha256"] != m0_sha
                               or source["target_source"] != "native_timeline_plan"):
        raise ValueError("R requires explicit native M0 anchor provenance")
    if role == "teacher_takeover" and source["target_source"] != "executed_teacher_six_point_command":
        raise ValueError("C requires an executed teacher command")
    if student["checkpoint_sha256"] != m0_sha:
        raise ValueError("capture checkpoint differs from M0; a verified same-frame M0 replay is required")
    timeline = pq.read_table(verified(episode / "timeline.parquet", hashes.get("timeline.parquet")),
                             columns=["agent_step", "carla_elapsed_seconds", "state", "plan",
                                      "carla_world_frame", "model_forward", "student_prediction_source_step"]).to_pylist()
    teacher = {}
    if role == "teacher_takeover":
        members = pq.read_table(verified(episode / "teacher_observation.parquet", hashes.get("teacher_observation.parquet")),
                                columns=["world_frame", "agent_step", "carla_elapsed_seconds", "control_authority",
                                         "teacher_version", "coordinate_frame", "sample_times_seconds",
                                         "trajectory_xy"]).to_pylist()
        teacher = {item["world_frame"]: item for item in members}
        if len(teacher) != len(members):
            raise ValueError("duplicate teacher frame")
    by_frame = {item["carla_world_frame"]: item for item in timeline}
    if len(by_frame) != len(timeline):
        raise ValueError("duplicate timeline frame")
    return by_frame, teacher


def project(path, inventory_path, expected_manifest_sha, model, m0_sha, *, archived_vad=None):
    start = time.perf_counter()
    verified(path, expected_manifest_sha)
    manifest = json.loads(path.read_text(encoding="utf-8"))
    routes = inventory_routes(inventory_path)
    target_frame = manifest["target_coordinate_frame"]
    if target_frame != model + "_planning_right_forward":
        raise ValueError("native coordinate contract does not match model")
    legacy = model == "vad" and archived_vad is not None
    if legacy:
        if (manifest["schema_version"] != "cached_takeover_dataset_v4"
                or manifest["student_model"] != "vad"
                or manifest["source_checkpoint_sha256"] != m0_sha
                or manifest["data_config"]["control_authority"] != "teacher_takeover"
                or manifest["target_source"] != "executed_teacher_six_point_command"
                or len(manifest["sources"]) != 1):
            raise ValueError("unexpected VAD archived dataset contract")
        for source in manifest["sources"]:
            source.update(sample_role="teacher_takeover", target_source=manifest["target_source"])
    elif model != "uniad" or manifest["schema_version"] not in {"cached_takeover_dataset_v6", "cached_takeover_dataset_v7"}:
        raise ValueError("unsupported native input format")
    config = manifest["data_config"]
    if config["target_interval_seconds"] != 0.5 or config["target_steps"] != 6:
        raise ValueError("expected six native 0.5-second targets")
    index_path = native_member(path, manifest["index"])
    arrays_path = native_member(path, manifest["arrays"])
    records = pq.read_table(index_path).to_pylist()
    with np.load(arrays_path, allow_pickle=False) as arrays:
        target, mask, current = (arrays[k] for k in ("targets", "masks", "current_mask"))
        if legacy:
            rol = np.full(len(target), "teacher_takeover")
            anchor_target, anchor_mask = np.zeros_like(target), np.zeros(len(target), dtype=bool)
            for row in records:
                row.update(sample_role="teacher_takeover", anchor_target=False)
        else:
            rol = arrays["sample_roles"]
            anchor_target, anchor_mask = arrays["anchor_targets"], arrays["anchor_mask"]
    n = manifest["sample_count"]
    if (len(records) != n or target.shape != (n, 6, 2) or mask.shape != (n, 6)
            or rol.shape != (n,) or current.shape != (n,) or anchor_target.shape != target.shape
            or anchor_mask.shape != (n,) or current.dtype != np.bool_ or anchor_mask.dtype != np.bool_
            or not np.array_equal(rol == "m0_anchor", anchor_mask)
            or not np.array_equal(anchor_target[anchor_mask], target[anchor_mask])
            or int(current.sum()) != manifest["new_episode_sample_count"]):
        raise ValueError("native dataset arrays and index disagree")
    sources = {s["episode_id"]: s for s in manifest["sources"]}
    if len(sources) != len(manifest["sources"]) or (not legacy and Counter(rol.tolist()) != Counter({
            k: v for k, v in manifest["sample_role_counts"].items() if v})):
        raise ValueError("inconsistent episode or role counts")
    new_ids = set(manifest["new_episode_ids"])
    seen, active_episode = set(), None
    m0, state_features, rows = [], [], []
    for i, row in enumerate(records):
        eid, frame = row["episode_id"], row["world_frame"]
        source = sources[eid]
        route = str(source["route_id"])
        split, family = routes[route]
        role = row["sample_role"]
        if (split != "train_seed" or (eid, frame) in seen or role != rol[i]
                or role != source["sample_role"] or row["anchor_target"] != bool(anchor_mask[i])
                or (eid in new_ids) != bool(current[i]) or row["valid_command_points"] != int(mask[i].sum())
                or not row["clip"] or not np.isfinite(row["time"])):
            raise ValueError("invalid route split, duplicate frame or inconsistent native index")
        seen.add((eid, frame))
        if eid != active_episode:
            by_frame, teacher = episode_rows(source, model, m0_sha, archived_vad)
            active_episode = eid
        native = by_frame[frame]
        time_s, step = native["carla_elapsed_seconds"], native["agent_step"]
        if (not np.isfinite(time_s) or abs(time_s - row["time"]) > 1e-5
                or not native["model_forward"] or native["student_prediction_source_step"] != step):
            raise ValueError("prediction does not belong to the selected observation")
        if role == "teacher_takeover":
            label = teacher[frame]
            if (label["control_authority"] != "teacher" or label["agent_step"] != step
                    or label["teacher_version"] != source["teacher_version"]
                    or not np.isfinite(label["carla_elapsed_seconds"])
                    or abs(label["carla_elapsed_seconds"] - time_s) > 1e-5
                    or label["coordinate_frame"] != "carla_ego_x_forward_y_right"
                    or not np.allclose(label["sample_times_seconds"], np.arange(1, 7) * 0.5, rtol=0, atol=1e-6)
                    or not np.array_equal(np.asarray(label["trajectory_xy"], dtype=np.float32)[:, ::-1], target[i])):
                raise ValueError("teacher command and student observation do not match")
        state = native["state"]
        state_features.append([state_number(state, "speed"), vector_feature(state, "acceleration"),
                               vector_feature(state, "angular_velocity")])
        m0.append(native["plan"])
        rows.append((eid, route, family, frame, row["time"], row["clip"], role, bool(current[i])))
    prediction = np.asarray(m0, dtype=np.float64)
    loss_start = time.perf_counter()
    loss = trajectory_loss(prediction, target, mask)
    loss[anchor_mask] = np.nan
    metadata = {
        "schema_version": "native_selection_input_v1", "model": model,
        "round_index": manifest["training_round_index"], "native_manifest_sha256": expected_manifest_sha,
        "native_index_sha256": manifest["index"]["sha256"], "native_arrays_sha256": manifest["arrays"]["sha256"],
        "source_count": n, "inventory_sha256": INVENTORY_SHA, "route_xml_sha256": ROUTE_XML_SHA,
        "m0_sha256": m0_sha, "target_coordinate_frame": target_frame,
        "sources": {eid: {"route_id": str(s["route_id"]), "teacher_version": s["teacher_version"],
                          "input_sha256": s["input_sha256"]} for eid, s in sources.items()},
        "seconds": {"extract_verify": loss_start-start, "pointwise_loss": time.perf_counter()-loss_start},
    }
    return dict(metadata=json.dumps(metadata, sort_keys=True), rows=np.asarray(rows, dtype=str),
                target=target, mask=mask, m0=prediction, loss=loss, state=np.asarray(state_features))


def project_vad_archive(path, archive_sha, inventory, manifest_sha, m0_sha):
    """Read only the exact dataset and hash-bound core members of the VAD receipt."""
    verified(path, archive_sha)
    with tarfile.open(path) as archive, tempfile.TemporaryDirectory() as directory:
        root = Path(directory)
        def member(name):
            item = archive.getmember(name)
            if not item.isfile() or item.size > 128 * 1024**2:
                raise ValueError("unexpected archive member: " + name)
            with archive.extractfile(item) as stream:
                return stream.read()
        receipt = json.loads(member("19832/admission.json"))
        if (receipt["accepted"] is not True or receipt["reasons"] or receipt["route_id"] != "19832"
                or receipt["dataset_manifest_sha256"] != manifest_sha or receipt["inventory_sha256"] != INVENTORY_SHA
                or receipt["checkpoint_sha256"] != m0_sha or receipt["round_index"] != 1):
            raise ValueError("archive admission receipt does not match the frozen VAD dataset")
        dataset = root / "manifest.json"
        for name in ("manifest.json", "samples.npz", "samples.parquet"):
            (root / name).write_bytes(member("19832/dataset/" + name))
        manifest = json.loads(verified(dataset, manifest_sha).read_bytes())
        source, = manifest["sources"]
        episode_id = source["episode_id"]
        if (episode_id != receipt["episode_id"] or manifest["sample_count"] != receipt["selected_sample_count"]
                or source["input_sha256"]["manifest.json"] != receipt["raw_manifest_sha256"]):
            raise ValueError("archive episode membership differs from admission")
        prefix = source["episode"].split("/data/raw/", 1)[1]
        episode = root / "episode"
        episode.mkdir()
        for name in ("episode.json", "manifest.json", "timeline.parquet", "teacher_observation.parquet"):
            (episode / name).write_bytes(member("data/raw/" + prefix + "/" + name))
        packet = project(dataset, inventory, manifest_sha, "vad", m0_sha, archived_vad=episode)
        meta = json.loads(packet["metadata"])
        meta["archive"] = {"path": str(path.resolve()), "sha256": archive_sha,
                           "dataset_member": "19832/dataset/manifest.json", "admission_member": "19832/admission.json"}
        packet["metadata"] = json.dumps(meta, sort_keys=True)
        return packet


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--manifest", type=Path)
    source.add_argument("--vad-archive", type=Path)
    parser.add_argument("--archive-sha")
    parser.add_argument("--manifest-sha", required=True)
    parser.add_argument("--inventory", type=Path, required=True)
    parser.add_argument("--model", choices=["uniad", "vad"], required=True)
    parser.add_argument("--m0-sha", required=True)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.vad_archive:
        if args.model != "vad" or not args.archive_sha:
            parser.error("VAD archive requires --model vad and --archive-sha")
        data = project_vad_archive(args.vad_archive, args.archive_sha, args.inventory, args.manifest_sha, args.m0_sha)
    else:
        data = project(args.manifest, args.inventory, args.manifest_sha, args.model, args.m0_sha)
    if args.output is None:
        import io
        buffer = io.BytesIO()
        np.savez_compressed(buffer, **data)
        sys.stdout.buffer.write(buffer.getbuffer())
    else:
        with args.output.open("xb") as stream:
            np.savez_compressed(stream, **data)


if __name__ == "__main__":
    main()
