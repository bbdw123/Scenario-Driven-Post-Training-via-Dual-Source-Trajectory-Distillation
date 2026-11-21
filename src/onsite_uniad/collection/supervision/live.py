"""Capture complete primitives plus the official collector's candidate annotation."""
from __future__ import annotations

import gzip
import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from src.onsite_common.collection.supervision.depth import DepthSidecar
from src.onsite_common.collection.supervision.primitives import (
    actor_records, environment_records, exact_calibration, preserve_optional_nonfinite,
)
from src.onsite_common.collection.supervision.sources import (
    load_official, name_mapping, verify_sources,
)

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")


def json_default(value):
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if type(value).__module__ in ("carla", "carla.libcarla"):
        return str(value)
    raise TypeError("unsupported supervision value: " + str(type(value)))


def dump_json(path, payload):
    path = Path(path)
    text = json.dumps(payload, default=json_default, allow_nan=False)
    if path.name.endswith(".gz"):
        with gzip.open(str(path), "wt", encoding="utf8") as stream:
            stream.write(text)
    else:
        path.write_text(text + "\n")


class RouteContextProvider:
    """Local collector view; never mutates the evaluator's global provider."""
    def __init__(self, provider):
        self.provider = provider
        self._ego_actor = SimpleNamespace(route_plan=())

    def __getattr__(self, name):
        return getattr(self.provider, name)

    def set_route(self, route_nodes, carla):
        if not route_nodes:
            raise ValueError("official collector requires the current controller route")
        self._ego_actor.route_plan = tuple(
            (SimpleNamespace(location=carla.Location(x=float(xy[0]), y=float(xy[1]), z=0)), command)
            for xy, command in route_nodes)


class SupervisionCapture:
    def __init__(self, root, output, ego, specs, options):
        import carla
        self.carla = carla
        self.root, self.output = Path(root), Path(output)
        self.ego, self.world = ego, ego.get_world()
        self.specs = {s["id"]: s for s in specs if s["id"] in CAMERAS}
        if set(self.specs) != set(CAMERAS):
            raise ValueError("supervision requires six RGB cameras")
        self.options = options
        delta = self.world.get_settings().fixed_delta_seconds
        if delta is None or abs(delta - 1.0 / options["depth_hz"]) > 1e-6:
            raise ValueError("depth/RGB cadence must equal synchronous world cadence")
        self.official, self.utils = load_official(root, "collector")
        self.mapping = name_mapping(root)
        self.route_context = RouteContextProvider(self.official.CarlaDataProvider)
        self.official.CarlaDataProvider = self.route_context
        self.manager = self.official.Env_Manager()
        self.manager.world = self.world
        self.manager.manager = SimpleNamespace(ego_vehicles=[ego])
        # The pinned collector has no skeleton topology initializer. Its bone
        # visualization field is not read by prepare_B2D/dataset. Full raw bones
        # are preserved independently by actor_records (no lost GT primitives).
        self.manager.skeleton_links = ()
        lidar_spec = next(s for s in self.manager.sensors() if s["id"] == "LIDAR_TOP")
        self.virtual_lidar2ego = self.utils.get_matrix(
            location=[lidar_spec[k] for k in ("x", "y", "z")],
            rotation=[lidar_spec[k] for k in ("pitch", "roll", "yaw")])
        self.output.mkdir(parents=True, exist_ok=False)
        (self.output / "anno").mkdir()
        self.records = (self.output / "frames.jsonl").open("x")
        self.depth = None
        self.last_frame = None
        self.last_time = None
        self.count = 0
        self.rgb_sensors = None
        try:
            dump_json(self.output / "environment_objects.json.gz",
                      environment_records(self.world, carla))
            dump_json(self.output / "provenance.json", {
                "schema_version": "official_supervision_capture_v2",
                "sources": verify_sources(root), "options": options,
                "camera_specs": self.specs, "numpy_version": np.__version__,
                "opencv_version": cv2.__version__,
                "depth_encoding": "carla_packed_bgr24_png_lossless",
                "num_points_policy": "official_minus_one_without_lidar",
                "skeleton_policy": "full_raw_bones_preserved_no_visualization_topology",
                "lidar_is_virtual": True, "town": self.world.get_map().name,
            })
            self.depth = DepthSidecar(self.world, ego, self.specs, self.official, options)
        except Exception:
            self.records.close()
            raise

    def _bind_rgb_sensors(self, depth_frames):
        sensors = [a for a in self.world.get_actors().filter("sensor.camera.rgb")
                   if a.parent is not None and a.parent.id == self.ego.id]
        self.rgb_sensors = {}
        for camera, (_, pose) in depth_frames.items():
            spec = self.specs[camera]
            matches = [s for s in sensors if
                       np.allclose(s.get_transform().get_matrix(), pose.get_matrix(), atol=2e-4, rtol=0)
                       and int(s.attributes["image_size_x"]) == spec["width"]
                       and int(s.attributes["image_size_y"]) == spec["height"]
                       and abs(float(s.attributes["fov"]) - spec["fov"]) < 1e-5]
            if len(matches) != 1:
                raise RuntimeError("cannot uniquely match depth to actual RGB sensor: " + camera)
            self.rgb_sensors[camera] = matches[0]

    def capture(self, tick, raw_imu, timestamp, model_calibration, route_nodes):
        frames = tick["sensor_frame_ids"]
        if set(frames) != set(CAMERAS) or len(set(frames.values())) != 1:
            raise ValueError("consumed six-camera frame IDs disagree")
        frame = int(next(iter(frames.values())))
        stamp = self.world.get_snapshot()
        if stamp.frame != frame or abs(stamp.timestamp.elapsed_seconds - timestamp) > 1e-5:
            raise RuntimeError("supervision world/RGB timestamp mismatch")
        if self.last_frame is not None:
            if frame != self.last_frame + 1 or abs(timestamp - self.last_time - 0.05) > 1e-5:
                raise RuntimeError("supervision cannot hide dropped world/RGB frames")
        if shutil.disk_usage(self.output).free < self.options["min_free_bytes"]:
            raise RuntimeError("supervision reached configured disk low watermark")
        depth_frames = self.depth.capture(frame, timestamp)
        if self.rgb_sensors is None:
            self._bind_rgb_sensors(depth_frames)
        for camera, (_, pose) in depth_frames.items():
            if not np.allclose(self.rgb_sensors[camera].get_transform().get_matrix(),
                               pose.get_matrix(), atol=2e-4, rtol=0):
                raise RuntimeError("RGB/depth extrinsic mismatch: " + camera)
        calibration = exact_calibration(self.ego, depth_frames, self.specs,
                                        self.utils, self.virtual_lidar2ego, frame, timestamp)
        calibration["model_calibration"] = model_calibration
        for camera in CAMERAS:
            calibration["cameras"][camera]["rgb_sensor_actor_id"] = self.rgb_sensors[camera].id
            calibration["cameras"][camera]["depth_sensor_actor_id"] = self.depth.sensors[camera].id
        depth_paths = {}
        for camera, (packed, _) in depth_frames.items():
            path = self.output / "depth_sensor_frames" / camera / ("%08d.png" % frame)
            path.parent.mkdir(parents=True, exist_ok=True)
            if not cv2.imwrite(str(path), packed):
                raise IOError("failed to write packed depth: " + str(path))
            depth_paths[camera] = str(path.relative_to(self.output))
        objects = actor_records(self.world, frame, self.mapping)
        # Each 20 Hz observation belongs to one independent 10 Hz phase.
        # The pinned official preprocessor runs separately on each phase so
        # its fixed 10 Hz velocity semantics remain unchanged.
        annotation_phase = self.count % 2
        annotation_index = self.count // 2
        self.route_context.set_route(route_nodes, self.carla)
        boxes = self.manager.get_bounding_boxes(lidar=None, radar=None)
        pose = self.ego.get_transform()
        control = self.ego.get_control()
        sensors = dict(calibration["cameras"])
        sensors["LIDAR_TOP"] = {
            "lidar2ego": calibration["lidar2ego"], "world2lidar": calibration["world2lidar"]}
        near = tick["command_near_xy"]
        command = tick["command_near"]
        annotation = {
            "frame_id": frame, "timestamp": timestamp, "annotation_index": annotation_index,
            "annotation_phase": annotation_phase, "forward_ordinal": self.count,
            "x": pose.location.x, "y": pose.location.y,
            "theta": None if np.isnan(raw_imu[-1]) else float(raw_imu[-1]),
            "theta_nan": bool(np.isnan(raw_imu[-1])),
            "speed": tick["speed"], "acceleration": np.asarray(raw_imu[:3]),
            "angular_velocity": np.asarray(raw_imu[3:6]),
            "x_command_near": float(near[0]), "y_command_near": float(near[1]),
            "command_near": int(command.value),
            # No far navigation planner is run solely for GT. These are
            # explicitly unavailable; the I/O adapter never uses them as labels.
            "x_command_far": None, "y_command_far": None, "command_far": None,
            "navigation_far_available": False,
            "affects_ego_route_context": {
                "source": "student_route_planner_remaining_world_xy",
                "remaining_nodes": len(route_nodes),
                "official_window_xy": [np.asarray(xy).tolist() for xy, _ in route_nodes[:50]]},
            "bounding_boxes": boxes, "sensors": sensors, "depth_paths": depth_paths,
            "applied_control": {"throttle": control.throttle, "steer": control.steer,
                                "brake": control.brake},
        }
        phase_dir = self.output / "anno" / ("phase_%d" % annotation_phase)
        phase_dir.mkdir(exist_ok=True)
        dump_json(phase_dir / ("%05d.json.gz" % annotation_index),
                  preserve_optional_nonfinite(annotation))
        if self.world.get_snapshot().frame != frame:
            raise RuntimeError("world advanced during privileged observation")
        model_input = preserve_optional_nonfinite({
            "frame_id": frame, "timestamp": timestamp,
            "sensor_frame_ids": frames,
            "gps": tick["gps"], "position_xy": tick["pos"],
            "speed_mps": tick["speed"], "compass": tick["compass"],
            "acceleration": tick["acceleration"],
            "angular_velocity": tick["angular_velocity"],
            "raw_imu": raw_imu,
            "command_near": int(tick["command_near"].value),
            "command_near_xy": tick["command_near_xy"],
        })
        row = {"schema_version": "supervision_frame_v2", "frame_id": frame,
               "model_input": model_input,
               "timestamp": timestamp, "annotation_index": annotation_index,
               "annotation_phase": annotation_phase, "forward_ordinal": self.count,
               "depth_paths": depth_paths, "calibration": calibration, "objects": objects}
        self.records.write(json.dumps(row, default=json_default, allow_nan=False) + "\n")
        self.records.flush()
        self.last_frame, self.last_time = frame, timestamp
        self.count += 1

    def close(self):
        try:
            if self.depth is not None:
                self.depth.close()
        finally:
            self.records.close()
