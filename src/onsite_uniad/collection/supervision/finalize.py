"""Atomic raw attachment and unmodified official B2D preprocessing I/O adapter."""
from __future__ import annotations

import gzip
import json
import pickle
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from src.onsite_common.collection.supervision.sources import (
    load_module_file, load_official, name_mapping, verify_sources,
)
from src.onsite_common.collection.supervision.primitives import restore_nonfinite
from .live import CAMERAS


class ModuleProxy:
    def __init__(self, module, **overrides):
        self.module = module
        self.overrides = overrides

    def __getattr__(self, key):
        return self.overrides[key] if key in self.overrides else getattr(self.module, key)


def official_depth_png(packed, convert_depth):
    if packed.dtype != np.uint8 or packed.ndim != 3 or packed.shape[2] != 3:
        raise ValueError("depth must be lossless CARLA packed BGR24")
    # Exact original collector save/read path, including OpenCV uint8 saturation.
    success, encoded = cv2.imencode(".png", convert_depth(packed))
    if not success:
        raise IOError("official depth encoding failed")
    return cv2.imdecode(encoded, cv2.IMREAD_COLOR)


def _safe_asset(root, relative):
    path = (Path(root) / relative).resolve()
    path.relative_to(Path(root).resolve())
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def run_official_preprocess(root, source, annotations, town):
    """Reuse the full upstream loop; overrides translate storage/control I/O only.

    No replacement box, visibility, velocity or coordinate algorithm.
    Unknown far navigation fields stay NaN in this tracking-only fixture.
    """
    root, source = Path(root), Path(source)
    official, _ = load_official(root, "prepare")
    manifest = verify_sources(root)
    utils = load_module_file(root / manifest["files"]["collector_utils"]["path"], "_onsite_depth_utils")
    by_index = {int(a["annotation_index"]): a for a in annotations}
    if sorted(by_index) != list(range(len(annotations))):
        raise ValueError("official annotations must be a contiguous 10 Hz prefix")
    times = [a["timestamp"] for a in annotations]
    if len(times) > 1 and not np.allclose(np.diff(times), 0.1, atol=1e-5, rtol=0):
        raise ValueError("official preprocessor requires 10 Hz annotation timestamps")
    state = {"frame": None, "object": None, "camera": 0}
    trace = {}

    def read_depth(path):
        path = Path(path)
        index = int(path.stem)
        folder = path.parent.name.replace("depth_", "rgb_")
        camera = next(k for k, v in official.CAMERA_TO_FOLDER_MAP.items() if v == folder)
        packed = cv2.imread(str(_safe_asset(source, by_index[index]["depth_paths"][camera])),
                            cv2.IMREAD_UNCHANGED)
        if packed is None:
            raise ValueError("unreadable depth for annotation {}".format(index))
        return official_depth_png(packed, utils.convert_depth)

    def read_control(path, **kwargs):
        index = int(Path(path).stem) + 1
        if Path(path).parent.name != "expert_assessment" or index not in by_index:
            raise ValueError("unexpected official preprocessor array input: " + str(path))
        state["frame"] = index
        # Transport key only, never a fabricated expert action or training label.
        return {"arr_0": np.asarray([index], dtype=np.int64)}

    def get_control(index):
        control = by_index[int(index)]["applied_control"]
        return control["throttle"], control["steer"], control["brake"]

    original_pose = official.get_npc2world
    original_visibility = official.calculate_occlusion_stats

    def record_pose(npc):
        state["object"], state["camera"] = str(npc["id"]), 0
        return original_pose(npc)

    def record_visibility(*args, **kwargs):
        result = original_visibility(*args, **kwargs)
        key = (state["frame"], state["object"])
        camera = official.CAMERAS[state["camera"]]
        state["camera"] += 1
        trace.setdefault(key, {})[camera] = {
            "evaluated": True, "visible_vertices": int(result[0]),
            "invisible_vertices": int(result[1]), "outside_vertices": int(result[2])}
        return result

    official.np = ModuleProxy(np, load=read_control)
    official.cv2 = ModuleProxy(cv2, imread=read_depth)
    official.get_action = get_control
    official.get_npc2world = record_pose
    official.calculate_occlusion_stats = record_visibility
    folder = "v1/Route_{}_onsite".format(town.split("/")[-1])
    with tempfile.TemporaryDirectory(prefix="b2d-annotation-") as temporary:
        temporary = Path(temporary)
        anno_dir = temporary / folder / "anno"
        anno_dir.mkdir(parents=True)
        for ann in annotations:
            adapted = restore_nonfinite(ann)
            if adapted.get("theta_nan") is True and adapted["theta"] is None:
                adapted["theta"] = float("nan")  # preserve official nan_to_num semantics
            for key in ("x_command_far", "y_command_far", "command_far"):
                if adapted[key] is None:
                    adapted[key] = float("nan")
            with gzip.open(str(anno_dir / ("%05d.json.gz" % ann["annotation_index"])), "wt") as stream:
                json.dump(adapted, stream)
        official.DATAROOT = str(temporary)
        official.OUT_DIR = str(temporary)
        official.preprocess([folder], 1, "infos", "capture")
        with (temporary / "infos/b2d_infos_capture_1.pkl").open("rb") as stream:
            infos = pickle.load(stream)
    return infos, trace



def preprocess_recorded_annotations(root, source, annotations, town, capture_v2):
    """Preserve actual time while preprocessing contiguous takeover clips.

    The official loop uses the preceding 10 Hz position for velocity. Never
    concatenate disjoint interventions or pretend their missing time is 0.1 s.
    Local indices below are transport keys only; recorded identities remain
    unchanged and separate native scene folders terminate history/future masks.
    """
    if not capture_v2:
        return run_official_preprocess(root, source, annotations, town)
    ordered = sorted(annotations, key=lambda ann: int(ann["forward_ordinal"]))
    clips = []
    previous = None
    for ann in ordered:
        ordinal = int(ann["forward_ordinal"])
        phase = int(ann["annotation_phase"])
        if phase not in (0, 1) or ordinal < 0 or ordinal != 2 * int(ann["annotation_index"]) + phase:
            raise ValueError("20 Hz annotation phase/ordinal mismatch")
        if previous is not None:
            delta = ordinal - int(previous["forward_ordinal"])
            if delta <= 0 or not np.isclose(
                    float(ann["timestamp"]) - float(previous["timestamp"]),
                    delta * 0.05, atol=1e-5, rtol=0):
                raise ValueError("20 Hz annotation ordinal/timestamp mismatch")
        if previous is None or ordinal != int(previous["forward_ordinal"]) + 1:
            clips.append([])
        clips[-1].append(ann)
        previous = ann
    results, visibility = [], {}
    for clip in clips:
        clip_start = int(clip[0]["forward_ordinal"])
        for phase in (0, 1):
            phase_annotations = [ann for ann in clip if int(ann["annotation_phase"]) == phase]
            if not phase_annotations:
                continue
            transported = [dict(ann, annotation_index=index)
                           for index, ann in enumerate(phase_annotations)]
            phase_infos, phase_visibility = run_official_preprocess(
                root, source, transported, town)
            for info in phase_infos:
                ann = phase_annotations[int(info["frame_idx"])]
                info["frame_idx"] = int(ann["forward_ordinal"]) / 2.0
                info["_onsite_frame_id"] = int(ann["frame_id"])
                info["_onsite_forward_ordinal"] = int(ann["forward_ordinal"])
                info["folder"] += "/clip_{:08d}".format(clip_start)
                results.append(info)
            for (index, actor_id), camera_trace in phase_visibility.items():
                original_index = int(phase_annotations[index]["annotation_index"])
                visibility[(phase, original_index, actor_id)] = camera_trace
    results.sort(key=lambda info: int(info["_onsite_forward_ordinal"]))
    return results, visibility


def _parquet_rows(path, rows):
    # Full payload JSON preserves heterogeneous attributes, enums and raw bones;
    # typed identity columns allow selection without parsing every object.
    if not rows:
        raise ValueError("cannot write empty supervision table: " + str(path))
    pq.write_table(pa.Table.from_pylist(rows), str(path), compression="zstd")


def attach_supervision(collector, source, metric_rows, root):
    source = Path(source)
    if not source.is_dir():
        return False  # legacy v1 raw has no such capture; no parity upgrade.
    provenance = json.loads((source / "provenance.json").read_text())
    version = provenance["schema_version"]
    if version not in ("official_supervision_capture_v1", "official_supervision_capture_v2"):
        raise ValueError("unknown supervision capture schema: " + str(version))
    capture_v2 = version == "official_supervision_capture_v2"
    if provenance["sources"] != verify_sources(root):
        raise ValueError("capture/finalization official source identity changed")
    expected = {int(row["carla_world_frame"]) for row in metric_rows}
    refs_path = collector.stage / "model_input_refs_v1.parquet"
    if capture_v2 and not refs_path.is_file():
        raise ValueError("v2 supervision requires actual UniAD model-input refs")
    if refs_path.is_file():
        refs = pq.read_table(str(refs_path)).to_pylist()
        by_frame = {int(r["carla_world_frame"]): r for r in refs}
        if set(by_frame) != expected:
            raise ValueError("supervision model-input and metric frame sets disagree")
    if not expected:
        raise ValueError("supervision has no consumed metric frames")
    output = collector.stage
    objects_path = output / "actor_state_stream_v2.parquet"
    calibration_path = output / "sensor_calibration_v2.parquet"
    input_path = output / "model_input_state_v1.parquet"
    objects_writer = calibration_writer = input_writer = None
    annotations = []
    seen = set()
    try:
        with (source / "frames.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                if row.get("schema_version") != ("supervision_frame_v2" if capture_v2 else "supervision_frame_v1"):
                    raise ValueError("supervision frame schema disagrees with capture provenance")
                frame = int(row["frame_id"])
                if frame not in expected:
                    continue  # explicit recoverable prefix; never adds unused samples.
                if frame in seen:
                    raise ValueError("duplicate supervision frame")
                seen.add(frame)
                if capture_v2:
                    state = row.get("model_input")
                    if not isinstance(state, dict) or state.get("frame_id") != frame:
                        raise ValueError("missing exact online model input state at frame {}".format(frame))
                    if state.get("timestamp") != row["timestamp"]:
                        raise ValueError("online model input timestamp mismatch at frame {}".format(frame))
                    if set(state.get("sensor_frame_ids", {})) != set(CAMERAS) or any(
                            int(value) != frame for value in state["sensor_frame_ids"].values()):
                        raise ValueError("online model input sensor frames mismatch at frame {}".format(frame))
                    required = ("gps", "position_xy", "speed_mps", "compass",
                                "acceleration", "angular_velocity", "raw_imu",
                                "command_near", "command_near_xy")
                    if any(key not in state for key in required):
                        raise ValueError("incomplete online model input state at frame {}".format(frame))
                    if len(state["raw_imu"]) != 7:
                        raise ValueError("online raw IMU must have seven original components")
                    numeric = {"gps": 2, "position_xy": 2,
                               "acceleration": 3, "angular_velocity": 3,
                               "command_near_xy": 2}
                    for key, length in numeric.items():
                        values = np.asarray(state[key], dtype=np.float64)
                        if values.shape != (length,) or not np.isfinite(values).all():
                            raise ValueError("online model input {} is invalid at {}".format(key, frame))
                    if not np.isfinite([state["speed_mps"], state["compass"]]).all():
                        raise ValueError("online speed/compass is invalid at {}".format(frame))
                    ref = by_frame[frame]
                    for camera in CAMERAS:
                        key = camera.lower() + "_frame_id"
                        if key not in ref or int(ref[key]) != int(state["sensor_frame_ids"][camera]):
                            raise ValueError("online sensor/ref frame mismatch: " + camera)
                    if ("carla_elapsed_seconds" in ref and
                            abs(float(ref["carla_elapsed_seconds"]) - float(state["timestamp"])) > 1e-5):
                        raise ValueError("online sensor/ref time mismatch")
                    table = pa.Table.from_pylist([{
                        "frame_id": frame, "timestamp": row["timestamp"],
                        "payload_json": json.dumps(state, allow_nan=False)}])
                    if input_writer is None:
                        input_writer = pq.ParquetWriter(str(input_path), table.schema, compression="zstd")
                    input_writer.write_table(table)
                if set(row["depth_paths"]) != set(CAMERAS):
                    raise ValueError("missing supervision depth camera")
                for camera, relative in row["depth_paths"].items():
                    if relative != "depth_sensor_frames/{}/{:08d}.png".format(camera, frame):
                        raise ValueError("depth path/frame ID mismatch")
                    asset = _safe_asset(source, relative)
                    pixels = cv2.imread(str(asset), cv2.IMREAD_UNCHANGED)
                    camera_calibration = row["calibration"]["cameras"][camera]
                    if (pixels is None or pixels.dtype != np.uint8 or
                            pixels.shape != (camera_calibration["height"], camera_calibration["width"], 3)):
                        raise ValueError("packed depth shape/encoding mismatch")
                    collector.copy_asset(asset, relative)
                objects = [{"frame_id": frame, "object_id": obj["object_id"],
                            "type_id": obj["type_id"],
                            "payload_json": json.dumps(obj, allow_nan=False)}
                           for obj in row["objects"]]
                table = pa.Table.from_pylist(objects)
                if objects_writer is None:
                    objects_writer = pq.ParquetWriter(str(objects_path), table.schema, compression="zstd")
                objects_writer.write_table(table)
                table = pa.Table.from_pylist([{
                    "frame_id": frame, "timestamp": row["timestamp"],
                    "payload_json": json.dumps(row["calibration"], allow_nan=False)}])
                if calibration_writer is None:
                    calibration_writer = pq.ParquetWriter(str(calibration_path), table.schema, compression="zstd")
                calibration_writer.write_table(table)
                index = row["annotation_index"]
                if capture_v2 and index is None:
                    raise ValueError("v2 supervision requires an official annotation at every consumed frame")
                if index is not None:
                    phase = int(row["annotation_phase"]) if capture_v2 else 0
                    ordinal = int(row["forward_ordinal"]) if capture_v2 else 2 * int(index)
                    if capture_v2 and (phase not in (0, 1) or ordinal != 2 * int(index) + phase):
                        raise ValueError("20 Hz frame annotation phase/ordinal mismatch")
                    path = (source / "anno" / ("phase_%d" % phase) /
                            ("%05d.json.gz" % index)) if capture_v2 else (
                            source / "anno" / ("%05d.json.gz" % index))
                    with gzip.open(str(path), "rt") as annotation_stream:
                        ann = json.load(annotation_stream)
                    if ann["frame_id"] != frame or ann["depth_paths"] != row["depth_paths"]:
                        raise ValueError("official annotation/depth/consumed frame mismatch")
                    if capture_v2 and (int(ann["annotation_phase"]) != phase or
                                       int(ann["forward_ordinal"]) != ordinal):
                        raise ValueError("official annotation phase/ordinal mismatch")
                    annotations.append(ann)
                    relative = (("phase_%d/" % phase) if capture_v2 else "") + path.name
                    collector.copy_asset(path, "official_annotation_stream_v1/inputs/" + relative)
    finally:
        for writer in (objects_writer, calibration_writer, input_writer):
            if writer is not None:
                writer.close()
    if seen != expected:
        raise ValueError("missing consumed supervision frames: {}".format(sorted(expected - seen)[:20]))
    infos, visibility = preprocess_recorded_annotations(
        root, source, annotations, provenance["town"], capture_v2)
    stream_root = output / "official_annotation_stream_v1"
    stream_root.mkdir(exist_ok=True)
    mapping = name_mapping(root)
    by_index = ({int(info["_onsite_forward_ordinal"]): info for info in infos}
                if capture_v2 else {int(info["frame_idx"]): info for info in infos})
    rows = []
    for ann in annotations:
        index = int(ann["annotation_index"])
        phase = int(ann["annotation_phase"]) if capture_v2 else 0
        lookup = int(ann["forward_ordinal"]) if capture_v2 else index
        info = by_index.get(lookup)
        retained = {} if info is None else {int(i): k for k, i in enumerate(info["gt_ids"])}
        for obj in ann["bounding_boxes"]:
            identity = int(obj["id"])
            position = retained.get(identity)
            trace = visibility.get((phase, index, str(identity)) if capture_v2
                                   else (index, str(identity)), {})
            rows.append({
                "frame_id": ann["frame_id"], "annotation_index": index,
                "annotation_phase": phase, "forward_ordinal": lookup,
                "actor_id": identity, "type_id": obj["type_id"],
                "official_mapped_class": mapping.get(obj["type_id"]),
                "official_filtered": position is not None,
                "official_frame_retained": info is not None,
                "candidate_json": json.dumps(obj),
                "visibility_json": json.dumps({
                    c: trace.get(c, {"evaluated": False, "reason": "official_filter_or_short_circuit"})
                    for c in CAMERAS}),
                "target_json": None if position is None else json.dumps({
                    k: info[k][position].tolist() if isinstance(info[k][position], np.ndarray)
                    else info[k][position].item() if isinstance(info[k][position], np.generic)
                    else info[k][position]
                    for k in ("gt_boxes", "gt_names", "gt_ids", "num_points", "npc2world")}),
            })
    _parquet_rows(stream_root / "objects.parquet", rows)
    # Numeric infos are the official preprocessing fixture, not a handmade target.
    by_annotation = {a["annotation_index"]: a for a in annotations}
    for info in infos:
        frame = (int(info["_onsite_frame_id"]) if capture_v2
                 else by_annotation[int(info["frame_idx"])]["frame_id"])
        for camera in CAMERAS:
            info["sensors"][camera]["data_path"] = (
                "rgb_sensor_frames/{}/{:08d}.jpg".format(camera, frame))
    with (stream_root / "b2d_infos.pkl").open("wb") as stream:
        pickle.dump(infos, stream, protocol=4)
    frame_index = [{"annotation_index": a["annotation_index"], "frame_id": a["frame_id"],
                    "annotation_phase": int(a["annotation_phase"]) if capture_v2 else 0,
                    "forward_ordinal": int(a["forward_ordinal"]) if capture_v2 else 2 * int(a["annotation_index"]),
                    "timestamp": a["timestamp"],
                    "official_frame_retained": (int(a["forward_ordinal"]) if capture_v2
                                                else int(a["annotation_index"])) in by_index}
                   for a in annotations]
    (stream_root / "frame_index.json").write_text(json.dumps(frame_index, indent=2) + "\n")
    collector.copy_asset(source / "environment_objects.json.gz", "environment_objects_v1.json.gz")
    provenance.update({
        "depth_frames": len(seen), "annotation_frames": len(annotations),
        "annotation_rate_hz": 20 if capture_v2 else 10,
        "official_preprocess_phase_rate_hz": 10,
        "official_retained_frames": len(infos), "official_empty_frames": len(annotations) - len(infos),
        "io_adapter": "prepare_B2D_exact_loop_packed_depth_actual_control_v1",
        "navigation_far_available": False,
        "rgb_path_adapter": "exact_consumed_sensor_frame_to_raw_relative_path",
    })
    (stream_root / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n")
    if capture_v2:
        collector.metadata["model_input_state_v1"] = {
            "available": True, "frames": len(seen), "path": "model_input_state_v1.parquet",
            "source": "exact_online_uniad_tick",
        }
    collector.metadata["supervision_v1"] = {
        "available": True, "depth_frames": len(seen), "annotation_frames": len(annotations),
        "official_retained_frames": len(infos),
        "provenance": "official_annotation_stream_v1/provenance.json",
        "depth_encoding": provenance["depth_encoding"],
    }
    return True
