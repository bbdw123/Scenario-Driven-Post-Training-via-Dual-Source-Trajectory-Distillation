"""Synthetic oracle tests; never advertised as real CARLA parity evidence."""
import copy
import gzip
import json
import pickle
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from src.onsite_common.collection.supervision.depth import ExactFrameBuffer
from src.onsite_common.collection.supervision.sources import load_official, verify_sources, load_module_file
from src.onsite_uniad.collection.supervision.finalize import (
    attach_supervision, official_depth_png, run_official_preprocess,
)
from src.onsite_uniad.collection.supervision.live import CAMERAS

ROOT = Path(__file__).resolve().parents[1]


def fixture_sequence(tmp_path, length=11, depth_m=100.0):
    manifest = verify_sources(ROOT)
    utils = load_module_file(ROOT / manifest["files"]["collector_utils"]["path"], "_test_utils")
    specs = {}
    packed_value = int(depth_m / 1000 * (256 ** 3 - 1))
    packed = np.empty((900, 1600, 3), dtype=np.uint8)
    packed[:] = [packed_value >> 16, (packed_value >> 8) & 255, packed_value & 255]
    source = tmp_path / "source"
    source.mkdir()
    depth_paths = {}
    for cam in CAMERAS:
        path = source / (cam + ".png")
        assert cv2.imwrite(str(path), packed)
        depth_paths[cam] = path.name
        specs[cam] = {"cam2ego": np.eye(4).tolist(), "world2cam": np.eye(4).tolist(),
                      "intrinsic": utils.build_projection_matrix(1600, 900, 70).tolist()}
    specs["LIDAR_TOP"] = {"lidar2ego": np.eye(4).tolist(), "world2lidar": np.eye(4).tolist()}
    ego = {"id": "1", "class": "ego_vehicle", "type_id": "vehicle.lincoln.mkz_2020",
           "extent": [2, 1, 1], "location": [0, 0, 0], "world2ego": np.eye(4).tolist()}
    annotations = []
    for index in range(length):
        boxes = [copy.deepcopy(ego)]
        for identity, klass, kind, x, y in (
                (2, "vehicle", "vehicle.audi.etron", 15.0 + index * 0.1, 0),
                (3, "walker", "walker.pedestrian.0001", 20.0 + index * 0.2, 3),
                (4, "traffic_sign", "static.prop.trafficcone01", 80.0, 0)):
            pose = np.eye(4)
            pose[:3, 3] = [x, y, 0]
            box = {"id": str(identity), "class": klass, "type_id": kind,
                   "location": [x, y, 0], "center": [x + .3, y, 1],
                   "extent": [1, .5, 1], "rotation": [0, 0, 15],
                   "speed": 1.0, "distance": x, "num_points": -1,
                   "bone": [["unused", index]]}
            if klass == "vehicle":
                box["world2vehicle"] = np.linalg.inv(pose).tolist()
            boxes.append(box)
        annotations.append({
            "annotation_index": index, "frame_id": 100 + index * 2, "timestamp": index * .1,
            "x": 0, "y": 0, "theta": np.pi / 2, "speed": 1,
            "acceleration": [0, 0, 0], "angular_velocity": [0, 0, 0],
            "x_command_near": 10, "y_command_near": 0, "command_near": 4,
            "x_command_far": None, "y_command_far": None, "command_far": None,
            "navigation_far_available": False, "bounding_boxes": boxes,
            "sensors": specs, "depth_paths": depth_paths,
            "applied_control": {"throttle": .7, "steer": 0, "brake": 0}})
    return source, annotations, packed, utils


def test_official_preprocessor_matches_disk_oracle(tmp_path):
    source, anns, packed, utils = fixture_sequence(tmp_path)
    actual, trace = run_official_preprocess(ROOT, source, anns, "Town05")
    official, _ = load_official(ROOT, "prepare")
    base = tmp_path / "oracle"
    folder = "v1/Route_Town05_onsite"
    route = base / folder
    (route / "anno").mkdir(parents=True)
    (route / "expert_assessment").mkdir()
    for ann in anns:
        raw = copy.deepcopy(ann)
        # Auxiliary navigation and bone fields cannot affect track/motion GT.
        raw.update(x_command_far=123, y_command_far=456, command_far=2)
        for obj in raw["bounding_boxes"]:
            obj["bone"] = ["intentionally different unused visualization"]
        index = ann["annotation_index"]
        with gzip.open(str(route / "anno" / ("%05d.json.gz" % index)), "wt") as stream:
            json.dump(raw, stream)
        np.savez(str(route / "expert_assessment" / ("%05d.npz" % (index - 1))),
                 np.asarray([5]))
        for camera, rgb_folder in official.CAMERA_TO_FOLDER_MAP.items():
            path = route / "camera" / rgb_folder.replace("rgb_", "depth_") / ("%05d.png" % index)
            path.parent.mkdir(parents=True, exist_ok=True)
            assert cv2.imwrite(str(path), utils.convert_depth(packed))
    official.DATAROOT, official.OUT_DIR = str(base), str(base)
    official.preprocess([folder], 1, "infos", "oracle")
    expected = pickle.loads((base / "infos/b2d_infos_oracle_1.pkl").read_bytes())
    assert len(actual) == len(expected) == len(anns)
    assert all(i["gt_ids"].tolist() == [2, 3] for i in actual)
    for a, b in zip(actual, expected):
        for field in ("gt_boxes", "gt_names", "gt_ids", "num_points", "npc2world",
                      "world2ego", "ego_translation", "ego_vel", "ego_accel", "ego_rotation_rate"):
            np.testing.assert_array_equal(a[field], b[field])
        assert a["throttle"] == b["throttle"] == .7
        for camera in CAMERAS + ("LIDAR_TOP",):
            for field in a["sensors"][camera]:
                np.testing.assert_array_equal(a["sensors"][camera][field], b["sensors"][camera][field])
    assert trace[(0, "2")]["CAM_FRONT"]["evaluated"]
    assert "CAM_FRONT_LEFT" not in trace[(0, "2")]  # original official short-circuit


def test_occluded_empty_frames_are_not_invented(tmp_path):
    source, anns, _, _ = fixture_sequence(tmp_path, length=1, depth_m=0)
    infos, trace = run_official_preprocess(ROOT, source, anns, "Town05")
    assert infos == []
    assert set(trace[(0, "2")]) == set(CAMERAS)


def test_official_preprocessor_rejects_wrong_cadence_and_escape(tmp_path):
    source, anns, _, _ = fixture_sequence(tmp_path, length=2)
    anns[1]["timestamp"] = .05
    with pytest.raises(ValueError, match="10 Hz"):
        run_official_preprocess(ROOT, source, anns, "Town05")
    anns[1]["timestamp"] = .1
    anns[0]["depth_paths"]["CAM_FRONT"] = "../escape.png"
    with pytest.raises(ValueError):
        run_official_preprocess(ROOT, source, anns, "Town05")


def test_exact_frame_queue_never_returns_nearest_or_stale():
    queue = ExactFrameBuffer(2)
    for frame in range(10, 14):
        queue.put(SimpleNamespace(frame=frame))
    with pytest.raises(RuntimeError, match="missing"):
        queue.take(11, .01)
    assert queue.take(12, .01).frame == 12
    assert queue.take(13, .01).frame == 13
    with pytest.raises(TimeoutError):
        queue.take(14, .001)


def test_depth_png_compatibility_is_exact_and_packed_input_untouched(tmp_path):
    source, _, packed, utils = fixture_sequence(tmp_path, length=1)
    before = packed.copy()
    result = official_depth_png(packed, utils.convert_depth)
    reference = source / "official.png"
    cv2.imwrite(str(reference), utils.convert_depth(packed))
    np.testing.assert_array_equal(result, cv2.imread(str(reference)))
    np.testing.assert_array_equal(before, packed)


def test_source_drift_is_rejected(tmp_path):
    manifest = verify_sources(ROOT)
    for item in manifest["files"].values():
        path = tmp_path / item["path"]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes((ROOT / item["path"]).read_bytes())
    path = tmp_path / "protocol/manifests/collection/official_annotation_sources_v1.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(manifest))
    (tmp_path / manifest["files"]["prepare"]["path"]).write_text("tampered")
    with pytest.raises(ValueError, match="SHA mismatch"):
        verify_sources(tmp_path)


@pytest.mark.parametrize("capture_version, selected", (
    (1, (100, 101, 102)), (2, (100, 101, 102)),
    (2, (101, 102)), (2, (100, 102)),
))
def test_finalizer_preserves_exact_consumed_clips(tmp_path, capture_version, selected):
    import shutil
    import pyarrow as pa
    import pyarrow.parquet as pq
    source, anns, _, _ = fixture_sequence(tmp_path, length=2)
    provenance = {"schema_version": "official_supervision_capture_v{}".format(capture_version),
                  "sources": verify_sources(ROOT), "town": "Town05",
                  "depth_encoding": "carla_packed_bgr24_png_lossless"}
    (source / "provenance.json").write_text(json.dumps(provenance))
    (source / "environment_objects.json.gz").write_bytes(gzip.compress(b"[]"))
    (source / "anno").mkdir()
    rows = []
    for offset in range(3):
        frame = 100 + offset
        paths = {}
        for camera in CAMERAS:
            relative = "depth_sensor_frames/{}/{:08d}.png".format(camera, frame)
            path = source / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source / (camera + ".png"), path)
            paths[camera] = relative
        index = offset // 2 if capture_version == 2 or offset % 2 == 0 else None
        if index is not None:
            import copy
            ann = copy.deepcopy(anns[index])
            ann["depth_paths"] = paths
            ann["frame_id"] = frame
            ann["timestamp"] = offset * .05
            if capture_version == 2:
                ann["annotation_phase"] = offset % 2
                ann["forward_ordinal"] = offset
                phase_dir = source / "anno" / ("phase_%d" % (offset % 2))
                phase_dir.mkdir(exist_ok=True)
                path = phase_dir / ("%05d.json.gz" % index)
            else:
                path = source / "anno" / ("%05d.json.gz" % index)
            with gzip.open(str(path), "wt") as stream:
                json.dump(ann, stream)
        model_input = {"frame_id": frame, "timestamp": offset * .05,
                       "sensor_frame_ids": {c: frame for c in CAMERAS},
                       "gps": [0.1, 0.2], "position_xy": [1.0, 2.0],
                       "speed_mps": 3.0, "compass": 0.4,
                       "acceleration": [0.0, 1.0, 2.0],
                       "angular_velocity": [0.0, 0.0, 0.1],
                       "raw_imu": [0.0] * 7, "command_near": 4,
                       "command_near_xy": [3.0, 4.0],
                       "unavailable_numeric_fields": {}}
        rows.append({"schema_version": "supervision_frame_v{}".format(capture_version),
                     "model_input": model_input if capture_version == 2 else None,
                     "frame_id": frame, "timestamp": offset * .05,
                     "annotation_index": index,
                     "annotation_phase": offset % 2 if capture_version == 2 else None,
                     "forward_ordinal": offset if capture_version == 2 else None,
                     "depth_paths": paths,
                     "objects": [{"object_id": "actor:1", "type_id": "vehicle.test",
                                  "bbox_local_rotation": [1, 2, 3]}],
                     "calibration": {"cameras": {c: {"width": 1600, "height": 900}
                                                 for c in CAMERAS}}})
    (source / "frames.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))

    class Collector:
        def __init__(self, stage):
            self.stage, self.metadata = stage, {}
            stage.mkdir()
        def copy_asset(self, source_path, relative):
            destination = self.stage / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source_path, destination)
    collector = Collector(tmp_path / "raw-stage")
    metrics = [{"carla_world_frame": f} for f in selected]
    refs = [dict(row, **{camera.lower() + "_frame_id": row["carla_world_frame"]
                         for camera in CAMERAS}) for row in metrics]
    pq.write_table(pa.Table.from_pylist(refs), str(collector.stage / "model_input_refs_v1.parquet"))
    assert attach_supervision(collector, source, metrics, ROOT)
    assert len(list((collector.stage / "depth_sensor_frames").glob("*/*.png"))) == 6 * len(selected)
    table = pq.read_table(str(collector.stage / "actor_state_stream_v2.parquet")).to_pylist()
    assert json.loads(table[0]["payload_json"])["bbox_local_rotation"] == [1, 2, 3]
    infos = pickle.loads((collector.stage / "official_annotation_stream_v1/b2d_infos.pkl").read_bytes())
    assert infos[-1]["sensors"]["CAM_FRONT"]["data_path"] == "rgb_sensor_frames/CAM_FRONT/00000102.jpg"
    if capture_version == 2:
        assert [i["frame_idx"] for i in infos] == [(f - 100) / 2.0 for f in selected]
        assert [i["_onsite_frame_id"] for i in infos] == list(selected)
        assert len(list((collector.stage / "official_annotation_stream_v1/inputs").rglob("*.json.gz"))) == len(selected)
    assert "tracking_motion_training_ready" not in collector.metadata["supervision_v1"]
    if capture_version == 2:
        input_rows = pq.read_table(str(collector.stage / "model_input_state_v1.parquet")).to_pylist()
        assert [r["frame_id"] for r in input_rows] == list(selected)
        assert json.loads(input_rows[1]["payload_json"])["position_xy"] == [1.0, 2.0]
        assert len({i["folder"] for i in infos}) == (2 if selected == (100, 102) else 1)
    else:
        assert not (collector.stage / "model_input_state_v1.parquet").exists()
    missing = Collector(tmp_path / "missing")
    if capture_version == 2:
        extra = {"carla_world_frame": 103, **{camera.lower() + "_frame_id": 103
                                               for camera in CAMERAS}}
        pq.write_table(pa.Table.from_pylist(refs + [extra]),
                       str(missing.stage / "model_input_refs_v1.parquet"))
    with pytest.raises(ValueError, match="missing consumed"):
        attach_supervision(missing, source, metrics + [{"carla_world_frame": 103}], ROOT)


def test_original_native_dataset_generates_history_future_and_masks(tmp_path):
    import os
    import subprocess
    import sys
    source, anns, _, _ = fixture_sequence(tmp_path, length=11)
    infos, _ = run_official_preprocess(ROOT, source, anns, "Town05")
    data_path = tmp_path / "infos.pkl"
    data_path.write_bytes(pickle.dumps(infos))
    program = """
import copy, pickle, sys
from pathlib import Path
import numpy as np
from src.onsite_uniad.native.recorded_supervision import official_dataset_targets, temporal_index_valid
from src.onsite_common.collection.supervision.sources import verify_sources
root = Path(sys.argv[1]); infos = pickle.loads(Path(sys.argv[2]).read_bytes())
cfg = root / verify_sources(root)["files"]["native_config"]["path"]
targets = official_dataset_targets(infos, cfg)
raw = targets.dataset.get_ann_info(5)
native = targets.annotation(5)
assert native["gt_fut_traj"].shape == (2, 12, 2)
assert native["gt_past_traj"].shape == (2, 8, 2)
for key in ("gt_fut_traj", "gt_fut_traj_mask", "gt_past_traj", "gt_past_traj_mask"):
    np.testing.assert_array_equal(native[key], raw[key])
assert native["gt_fut_traj_mask"].sum() > 0
assert native["gt_past_traj_mask"].sum() > 0
np.testing.assert_allclose(native["gt_bboxes_3d"].tensor.numpy()[:,2],
                           infos[5]["gt_boxes"][:,2] - infos[5]["gt_boxes"][:,5]/2, atol=1e-6)
assert temporal_index_valid(infos, 5)
broken = copy.deepcopy(infos)
broken[10]["frame_idx"] = 11
assert not temporal_index_valid(broken, 5)
clips = copy.deepcopy(infos)
for item in clips[6:]:
    item["folder"] += "/next_takeover"
    item["frame_idx"] += 100
clip_targets = official_dataset_targets(clips, cfg)
assert clip_targets.annotation(0)["gt_fut_traj_mask"].sum() > 0
assert clip_targets.annotation(5)["gt_fut_traj_mask"].sum() == 0
assert clip_targets.annotation(5)["gt_past_traj_mask"].sum() > 0
assert temporal_index_valid(clips, 5)
print("official_native_dataset_targets=PASS")
"""
    env = dict(os.environ, PYTHONPATH=str(ROOT / "third_party/upstream/Bench2DriveZoo") + ":" + str(ROOT))
    completed = subprocess.run([sys.executable, "-c", program, str(ROOT), str(data_path)],
                               env=env, capture_output=True, text=True, timeout=90)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    assert "official_native_dataset_targets=PASS" in completed.stdout



def test_route_context_does_not_mutate_global_evaluator_provider():
    from src.onsite_uniad.collection.supervision.live import RouteContextProvider
    class Provider:
        get_world = staticmethod(lambda: "exact-world")
    fake_carla = SimpleNamespace(Location=lambda **kwargs: SimpleNamespace(**kwargs))
    context = RouteContextProvider(Provider)
    nodes = ((np.array([11., -4.]), 4), (np.array([12., -5.]), 4))
    context.set_route(nodes, fake_carla)
    assert not hasattr(Provider, "_ego_actor")
    assert context.get_world() == "exact-world"
    assert context._ego_actor.route_plan[0][0].location.x == 11.
    assert context._ego_actor.route_plan[0][0].location.y == -4.
    with pytest.raises(ValueError, match="current controller route"):
        context.set_route((), fake_carla)



def test_nonfinite_optional_actor_facts_are_explicit_not_zero():
    from src.onsite_common.collection.supervision.primitives import preserve_optional_nonfinite
    original = {"velocity": [0., float("nan"), float("inf")],
                "angular_velocity": [float("-inf"), 2., 3.], "object_id": "actor:7"}
    result = preserve_optional_nonfinite(original)
    assert result["velocity"] == [0., None, None]
    assert result["angular_velocity"] == [None, 2., 3.]
    assert result["unavailable_numeric_fields"] == {
        "/velocity/1": "nan", "/velocity/2": "+inf", "/angular_velocity/0": "-inf"}
    assert np.isnan(original["velocity"][1])
    json.dumps(result, allow_nan=False)


def test_official_nonfinite_fields_roundtrip_without_zero_fill(tmp_path):
    from src.onsite_common.collection.supervision.primitives import (
        preserve_optional_nonfinite, restore_nonfinite)
    source, anns, _, _ = fixture_sequence(tmp_path, length=1)
    original, _ = run_official_preprocess(ROOT, source, anns, "Town05")
    anns[0]["bounding_boxes"][1]["bone"] = np.array([np.nan, np.inf, -np.inf])
    transported = preserve_optional_nonfinite(anns[0])
    json.dumps(transported, allow_nan=False)
    assert transported["unavailable_numeric_fields"] == {
        "/bounding_boxes/1/bone/0": "nan",
        "/bounding_boxes/1/bone/1": "+inf",
        "/bounding_boxes/1/bone/2": "-inf"}
    restored = restore_nonfinite(transported)
    np.testing.assert_array_equal(restored["bounding_boxes"][1]["bone"], [np.nan, np.inf, -np.inf])
    actual, _ = run_official_preprocess(ROOT, source, [transported], "Town05")
    for key in ("gt_boxes", "gt_names", "gt_ids", "num_points", "npc2world"):
        np.testing.assert_array_equal(actual[0][key], original[0][key])
    transported["bounding_boxes"][1]["bone"][0] = 0
    with pytest.raises(ValueError, match="invalid nonfinite"):
        restore_nonfinite(transported)


def test_native_timebase_stops_at_recorded_clip_boundary():
    from src.onsite_uniad.native.recorded_supervision import temporal_index_valid
    infos = [{"folder": "clip_a", "frame_idx": i} for i in range(5)]
    infos += [{"folder": "clip_b", "frame_idx": i} for i in range(20, 25)]
    assert temporal_index_valid(infos, 3, past=2, future=3, stride=1)
    infos[4]["frame_idx"] = 7
    assert not temporal_index_valid(infos, 3, past=2, future=3, stride=1)
