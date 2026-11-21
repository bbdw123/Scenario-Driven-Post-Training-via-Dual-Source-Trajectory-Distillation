"""Build UniAD native sample descriptors from shared immutable episodes.

posttraining_v1 storage and privileged actor GT live in onsite_common. This
adapter only names UniAD temporal inputs, targets and capability requirements.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
from typing import Any, Mapping
from src.onsite_common.data_contract.raw.map_provenance import require_episode_official_map
from src.onsite_common.data_contract.derived.builder import BuildRequest, BuildResult, DerivedDatasetBuilder
from src.onsite_common.data_contract.derived.privileged import derive_privileged, derive_privileged_targets

# Verified in third_party/upstream/Bench2DriveZoo/adzoo/uniad/configs/
# stage2_e2e/base_e2e_b2d.py. Online recursive BEV history is recorded
# separately in shared model_input_refs_v1, without a fixed queue cap.
UNIAD_NATIVE_QUEUE_LENGTH = 3

def build(ep: Path, out: Path) -> int:
    ep, out = Path(ep), Path(out)
    require_episode_official_map(ep)
    out.mkdir(parents=True, exist_ok=True)
    meta = json.loads((ep / "episode.json").read_text(encoding="utf-8"))
    if not isinstance(meta, dict) or not isinstance(meta.get("schema"), dict):
        raise ValueError("raw episode metadata must include a schema mapping")
    schema = meta["schema"]
    for key in ("schema_version", "evaluator_namespace", "generator_version"):
        if not isinstance(schema.get(key), str) or not schema[key]:
            raise ValueError("raw episode schema missing {}".format(key))
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("pyarrow required for Parquet conversion") from exc
    timeline = pq.read_table(ep / "timeline.parquet").to_pylist()
    if not timeline:
        raise ValueError("empty timeline")
    model_refs_path = ep / "model_input_refs_v1.parquet"
    model_refs = (pq.read_table(model_refs_path).to_pylist()
                  if model_refs_path.is_file() else [])
    refs_by_step = {int(row["agent_step"]): row for row in model_refs}
    if len(refs_by_step) != len(model_refs):
        raise ValueError("model input refs contain duplicate forward steps")
    native_keys = [
        "img", "img_metas", "gt_bboxes_3d", "gt_labels_3d", "gt_inds", "timestamp",
        "l2g_r_mat", "l2g_t", "gt_fut_traj", "gt_fut_traj_mask", "gt_past_traj",
        "gt_past_traj_mask", "gt_sdc_bbox", "gt_sdc_label", "gt_sdc_fut_traj",
        "gt_sdc_fut_traj_mask", "gt_lane_labels", "gt_lane_bboxes", "gt_lane_masks",
        "gt_segmentation", "gt_instance", "gt_centerness", "gt_offset", "gt_flow",
        "gt_backward_flow", "gt_occ_has_invalid_frame", "gt_occ_img_is_valid",
        "gt_future_boxes", "gt_future_labels", "sdc_planning", "sdc_planning_mask",
        "command",
    ]
    samples = []
    heavy_rows = [row for row in timeline
                  if (ep / "rgb" / "{:08d}".format(int(row["agent_step"]))).is_dir()]
    for index, row in enumerate(heavy_rows):
        step = int(row["agent_step"])
        teacher_path = ep / "teacher" / "{:08d}.npz".format(step)
        diagnostic_path = ep / "teacher_candidates" / "{:08d}.npz".format(step)
        formal_candidates = False
        if teacher_path.is_file():
            import numpy as np
            with np.load(teacher_path, allow_pickle=False) as arrays:
                formal_candidates = "candidate_trajectories" in arrays.files
        forward_ref = refs_by_step.get(step)
        history = (list(forward_ref["history_forward_ids"])
                   if forward_ref is not None else [])
        if forward_ref is not None and forward_ref.get("history_length") is not None:
            if forward_ref["history_length"] != len(history):
                raise ValueError("model input ref history_length differs from forward IDs")
        sensor_assets = ({camera: "rgb_sensor_frames/{}/{:08d}.jpg".format(
            camera, int(forward_ref[camera.lower() + "_frame_id"]))
            for camera in ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
                           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")}
            if forward_ref is not None else None)
        samples.append({
            "agent_step": step,
            "carla_elapsed_seconds": float(row["carla_elapsed_seconds"]),
            "carla_world_frame": row.get("carla_world_frame"),
            "sensor_frame_ids": row.get("sensor_frame_ids"),
            "model_forward": row.get("model_forward"),
            "heavy_capture_index": row.get("heavy_capture_index"),
            "schema_version": "uniad_derived_v1",
            "observation_ref": step,
            "rgb_ref": "rgb/{:08d}".format(step),
            "gt_ref": "gt/{:08d}.npz".format(step) if (ep / "gt" / "{:08d}.npz".format(step)).is_file() else None,
            "privileged_gt_ref": "gt/{:08d}.npz".format(step) if (ep / "gt" / "{:08d}.npz".format(step)).is_file() else None,
            "teacher_ref": "teacher/{:08d}.npz".format(step) if teacher_path.is_file() else None,
            "teacher_candidate_ref": "teacher/{:08d}.npz".format(step) if formal_candidates else None,
            "diagnostic_candidate_ref": ("teacher_candidates/{:08d}.npz".format(step)
                                         if diagnostic_path.is_file() else None),
            "student_ref": "student/{:08d}.npz".format(step) if (ep / "student" / "{:08d}.npz".format(step)).is_file() else None,
            "native_keys": native_keys,
            "temporal_history": UNIAD_NATIVE_QUEUE_LENGTH,
            "temporal_history_steps": history[-UNIAD_NATIVE_QUEUE_LENGTH:],
            "temporal_history_complete": len(history) >= UNIAD_NATIVE_QUEUE_LENGTH,
            "online_causal_history_forward_ids": history,
            "online_causal_history_length": len(history),
            "online_model_forward_id": (forward_ref["model_forward_id"]
                                        if forward_ref is not None else None),
            "online_sensor_asset_refs": sensor_assets,
            "online_forward_sensor_mapping_complete": forward_ref is not None,
            "command": row.get("command"),
            "mask_ref": "teacher/{:08d}.npz".format(step) if (ep / "teacher" / "{:08d}.npz".format(step)).is_file() else None,
        })
    privileged = derive_privileged(ep, out)
    target_dir = out / "privileged_targets_v1"
    target_manifest = target_dir / "manifest.json"
    required_target_files = (
        ep / "actor_state_stream_v1.parquet",
        ep / "world_observer_index_v1.parquet",
        ep / "model_input_refs_v1.parquet",
    )
    if target_manifest.is_file():
        target_summary = json.loads(target_manifest.read_text(encoding="utf-8"))
    elif all(path.is_file() for path in required_target_files):
        target_summary = derive_privileged_targets(ep, target_dir, overwrite=False)
    else:
        target_summary = {
            "schema_version": "privileged_targets_v1",
            "available": False,
            "reason": "raw actor/observer/model-input files unavailable",
            "ready_count": 0,
            "future_complete_count": 0,
        }
    descriptor = {
        "keys": native_keys, "shape": {"img": [3, 6, 3, 900, 1600],
        "gt_fut_traj": [9, 12, 2], "gt_fut_traj_mask": [9, 12, 2]},
        "dtype": {"img": "torch.float32", "gt_fut_traj": "torch.float32",
                  "gt_fut_traj_mask": "torch.float32"},
        "mask": "gt_fut_traj_mask", "trajectory": "gt_fut_traj",
        "command": "command", "ego_state": ["l2g_t", "l2g_r_mat"],
        "temporal_history": UNIAD_NATIVE_QUEUE_LENGTH,
        "online_causal_history": "model_input_refs_v1.history_forward_ids",
        "student_output": "student_ref",
        "materialization_state": "descriptor_only",
    }
    for sample in samples:
        sample.update({"keys": descriptor["keys"], "shape": descriptor["shape"],
                       "dtype": descriptor["dtype"], "mask": descriptor["mask"],
                       "trajectory": descriptor["trajectory"],
                       "ego_state": descriptor["ego_state"]})
    facts = {
        "rgb": any(sample["rgb_ref"] for sample in samples),
        "ego_state": any(sample["gt_ref"] for sample in samples),
        "teacher_selected": any(sample["teacher_ref"] for sample in samples),
        "teacher_candidates": any(sample["teacher_candidate_ref"] for sample in samples),
        "teacher_candidate_diagnostics": any(sample["diagnostic_candidate_ref"] for sample in samples),
        "actor_state": privileged.get("available") is True,
        "privileged_targets": target_summary.get("ready_count", 0) > 0,
        "privileged_future_targets": target_summary.get("future_complete_count", 0) > 0,
        "traffic_control": (ep / "traffic_control_stream_v1.parquet").is_file(),
        "future_trajectory": privileged.get("available") is True,
        "dynamic_occupancy": False,
        "student_outputs": any(sample["student_ref"] for sample in samples),
        "route_geometry": (ep / "route_geometry_v1.npz").is_file(),
        "forward_sensor_mapping_complete": (
            bool(model_refs)
            and all(sample["online_forward_sensor_mapping_complete"]
                    for sample in samples)),
    }
    (out / "samples.json").write_text(json.dumps(samples, indent=2) + "\n", encoding="utf-8")
    (out / "native_descriptor.json").write_text(json.dumps(descriptor, indent=2) + "\n", encoding="utf-8")
    (out / "manifest.json").write_text(json.dumps({
        "schema_version": "uniad_derived_v1",
        "evaluator_namespace": schema["evaluator_namespace"],
        "generator_version": "uniad_derived_builder_v1",
        "source_generator_version": schema["generator_version"],
        "source_episode": str(ep),
        "sample_count": len(samples),
        "episode_id": meta.get("identity", {}).get("episode_id"),
        "native_descriptor": "native_descriptor.json", "facts": facts,
        "privileged": privileged,
        "privileged_targets": target_summary,
    }, indent=2) + "\n", encoding="utf-8")
    return len(samples)

class UniADDerivedDatasetBuilder(DerivedDatasetBuilder):
    @property
    def model_name(self) -> str:
        return "uniad"

    def build(self, request: BuildRequest) -> BuildResult:
        if request.schema_version != "uniad_derived_v1":
            raise ValueError("UniAD builder requires uniad_derived_v1")
        count = build(request.episode, request.output)
        manifest = json.loads((request.output / "manifest.json").read_text(encoding="utf-8"))
        return BuildResult("PASS", str(request.output), int(count),
                           request.schema_version, manifest["facts"])

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("episode")
    parser.add_argument("output")
    parser.add_argument("--schema-version", default="uniad_derived_v1")
    args = parser.parse_args()
    result = UniADDerivedDatasetBuilder().build(
        BuildRequest(Path(args.episode), Path(args.output), args.schema_version)
    )
    print(json.dumps(result.to_dict(), indent=2, sort_keys=True))
    return 0 if result.status == "PASS" else 1

if __name__ == "__main__":
    raise SystemExit(main())
