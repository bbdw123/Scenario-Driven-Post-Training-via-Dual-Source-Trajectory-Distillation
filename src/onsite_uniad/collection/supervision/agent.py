"""Mixin adds privileged capture without changing student sensors or control."""
from __future__ import annotations

import json
import os
from pathlib import Path


class SupervisionMixin:
    def sensors(self):
        specs = super().sensors()
        options = json.loads(os.environ.get("ONSITE_SUPERVISION_CONFIG", '{"enabled": false}'))
        if options["enabled"] and getattr(self, "_supervision_capture", None) is None:
            if os.environ.get("ONSITE_COLLECT_SENSOR") != "1":
                raise ValueError("privileged sensors require explicit collection mode")
            from .live import SupervisionCapture
            root = Path(__file__).resolve().parents[4]
            output = Path(os.environ["SENSOR_TAP_ROOT"]) / "supervision_v1"
            self._supervision_capture = SupervisionCapture(
                root, output, self.hero_actor, specs, options)
        return specs

    def tick(self, input_data):
        tick = super().tick(input_data)
        if getattr(self, "_supervision_capture", None) is not None:
            if int(input_data["IMU"][0]) not in set(tick["sensor_frame_ids"].values()):
                raise RuntimeError("supervision IMU/RGB frame mismatch")
            tick["_supervision_raw_imu"] = input_data["IMU"][1].copy()
        return tick

    def _capture_sensor_tap(self, tick_data, carla_elapsed_seconds):
        capture = getattr(self, "_supervision_capture", None)
        if capture is not None:
            capture.capture(tick_data, tick_data["_supervision_raw_imu"], carla_elapsed_seconds,
                            {"lidar2cam": self.lidar2cam, "lidar2img": self.lidar2img},
                            tuple(self._route_planner.route))
        return super()._capture_sensor_tap(tick_data, carla_elapsed_seconds)

    def destroy(self):
        try:
            capture = getattr(self, "_supervision_capture", None)
            if capture is not None:
                capture.close()
                self._supervision_capture = None
        finally:
            super().destroy()
