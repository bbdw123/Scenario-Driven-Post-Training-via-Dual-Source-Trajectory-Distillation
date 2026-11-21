"""Read-only numerical gate for newly collected official tracking/motion fixtures."""
from __future__ import annotations
import copy
import gzip
import json
import pickle
from pathlib import Path
import numpy as np
from src.onsite_common.collection.supervision.sources import verify_sources
from src.onsite_common.data_contract.raw.episode import validate_episode_manifest
from src.onsite_uniad.collection.supervision.finalize import preprocess_recorded_annotations
from .tracking_targets import ObservedB2DTargets

TARGET_FIELDS = ("gt_boxes", "gt_names", "gt_ids", "num_points", "npc2world")


def temporal_index_valid(infos, index, past=4, future=12, stride=5, frame_step=1.0):
    current = float(infos[index]["frame_idx"])
    for direction, count in ((-1, past), (1, future)):
        for k in range(1, count + 1):
            adjacent = index + direction * k * stride
            if adjacent < 0 or adjacent >= len(infos):
                break
            if infos[adjacent]["folder"] != infos[index]["folder"]:
                break  # a recorded clip boundary legitimately terminates the mask
            if not np.isclose(float(infos[adjacent]["frame_idx"]),
                              current + direction * k * stride * frame_step, atol=1e-6):
                return False
    return True


def official_dataset_targets(infos, config, sample_interval=5):
    return ObservedB2DTargets(copy.deepcopy(infos), {i: i for i in range(len(infos))},
                              config, sample_interval=sample_interval)


def audit_recorded_episode(root, episode):
    root, episode = Path(root).resolve(), Path(episode).resolve()
    validate_episode_manifest(episode)
    stream = episode / "official_annotation_stream_v1"
    provenance = json.loads((stream / "provenance.json").read_text())
    sources = verify_sources(root)
    if provenance["sources"] != sources:
        raise ValueError("recorded fixture official source identity mismatch")
    annotations = []
    for path in sorted((stream / "inputs").rglob("*.json.gz")):
        with gzip.open(str(path), "rt") as reader:
            annotations.append(json.load(reader))
    capture_v2 = provenance["schema_version"] == "official_supervision_capture_v2"
    regenerated, _ = preprocess_recorded_annotations(
        root, episode, annotations, provenance["town"], capture_v2)
    saved = pickle.loads((stream / "b2d_infos.pkl").read_bytes())
    if len(saved) != len(regenerated):
        raise ValueError("official filtered frame set changed")
    config = root / sources["files"]["native_config"]["path"]
    for a, b in zip(saved, regenerated):
        for key in TARGET_FIELDS:
            np.testing.assert_array_equal(a[key], b[key], err_msg="recorded official field " + key)
        for camera, sensor in a["sensors"].items():
            if camera != "LIDAR_TOP":
                path = (episode / sensor["data_path"]).resolve()
                path.relative_to(episode)
                if not path.is_file():
                    raise ValueError("recorded annotation RGB is missing")
    sample_interval = 10 if capture_v2 else 5
    targets = official_dataset_targets(saved, config, sample_interval)
    valid_motion = valid_tracking = objects = future_valid_elements = 0
    per_frame = []
    for index, info in enumerate(saved):
        ann = targets.annotation(index)
        boxes = ann["gt_bboxes_3d"].tensor.cpu().numpy()
        if not np.isfinite(boxes).all():
            raise ValueError("official dataset returned nonfinite boxes")
        for key in ("gt_past_traj", "gt_past_traj_mask", "gt_fut_traj", "gt_fut_traj_mask"):
            if not np.isfinite(ann[key]).all():
                raise ValueError("official dataset returned nonfinite " + key)
        timebase = temporal_index_valid(saved, index, stride=sample_interval,
                                        frame_step=0.5 if capture_v2 else 1.0)
        valid_tracking += 1
        valid_motion += int(timebase)
        objects += len(boxes)
        if timebase:
            future_valid_elements += int(np.sum(ann["gt_fut_traj_mask"]))
        per_frame.append({"annotation_index": float(info["frame_idx"]),
                          "frame_id": int(info["_onsite_frame_id"]) if capture_v2 else None,
                          "tracking_native_target_valid": True,
                          "motion_timebase_valid": timebase,
                          "motion_reason": "official_timebase" if timebase else "official_filtered_frame_gap",
                          "object_count": len(boxes)})
    return {
        "schema_version": "recorded_official_supervision_audit_v1",
        "status": "PASS" if valid_tracking > 0 and valid_motion > 0 and future_valid_elements > 0 else "FAIL",
        "scope": "recorded_targets_and_official_dataset_no_model_forward",
        "episode": str(episode), "official_numeric_field_parity": True,
        "tracking_frames": valid_tracking, "motion_timebase_valid_frames": valid_motion,
        "objects_after_native_filters": objects, "future_mask_valid_elements": future_valid_elements,
        "frames": per_frame, "optimizer_created": False, "backward_called": False,
        "training_started": False, "native_loss_availability": "not_measured",
        "non_annotation_forwards": "none" if capture_v2 else "no_ground_truth_substitution",
    }
