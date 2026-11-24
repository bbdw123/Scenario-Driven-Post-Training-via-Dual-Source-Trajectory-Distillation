"""Teacher v4 standalone entry, using the unchanged UniAD PID and navigation."""
from __future__ import annotations

import importlib.util
import json
import math
import os
from pathlib import Path

import carla
import numpy as np
from scipy.optimize import fsolve
from Bench2DriveZoo.team_code.pid_controller import PIDController
from Bench2DriveZoo.team_code.planner import RoutePlanner
from srunner.scenariomanager.timer import GameTime

from src.onsite_common.teacher.versions import resolve_teacher
from src.onsite_common.teacher.v4.control_backend.shadow import TeacherV4ShadowAdapter
from src.onsite_common.experiments.seeds import read_seed_manifest
from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame

_spec = resolve_teacher("teacher_v4_multimodal")
_loader = importlib.util.spec_from_file_location("onsite_teacher_v4_planner", _spec.agent_path)
_module = importlib.util.module_from_spec(_loader)
_loader.loader.exec_module(_module)
TeacherV4Planner = getattr(_module, _module.get_entry_point())


def get_entry_point():
    return "OfficialTeacherV4Agent"


class OfficialTeacherV4Agent(TeacherV4Planner):
    """No model forward and no second Teacher actuator/filter."""

    def set_global_plan(self, gps, world):
        if not world:
            raise ValueError("Teacher requires a nonempty official route")
        self.org_dense_route_world_coord = world
        super().set_global_plan(gps, world)

    def setup(self, path_to_conf_file, route_index=None, traffic_manager=None):
        super().setup(path_to_conf_file, route_index, traffic_manager)
        seed = read_seed_manifest(Path(os.environ["ONSITE_SEED_MANIFEST"]))
        self._execution = None
        try:
            self._execution = TeacherV4ShadowAdapter(self, int(seed["teacher_candidate_seed"]))
            self._native_pid = PIDController()
            self._navigation = None
            self._timeline = []
        except BaseException as error:
            try:
                self.destroy()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise

    def sensors(self):
        return [
            dict(type="sensor.other.imu", x=0., y=0., z=0., roll=0., pitch=0., yaw=0.,
                 sensor_tick=.05, id="imu"),
            dict(type="sensor.other.gnss", x=0., y=0., z=0., sensor_tick=.01, id="GPS"),
            dict(type="sensor.speedometer", reading_frequency=20, id="SPEED"),
        ]

    def _navigation_target(self, gps, compass):
        # The official UniAD navigation initializes its GPS projection with
        # these equations. Use its RoutePlanner unchanged on the original plan.
        radius = 6378137.
        if self._navigation is None:
            start = self._global_plan_world_coord[0][0].location
            lon, lat = self._global_plan[0][0]["lon"], self._global_plan[0][0]["lat"]
            def equations(values):
                x, y = values
                scale = math.cos(x * math.pi / 180)
                return [
                    lon * scale - start.x * x * 180 / (math.pi * radius) - scale * y,
                    math.log(math.tan((lat + 90) * math.pi / 360)) * radius * scale
                    + start.y - scale * radius * math.log(math.tan((90 + x) * math.pi / 360)),
                ]
            result, info, status, message = fsolve(equations, [0., 0.], full_output=True)
            # UniAD uses the converged projection. MINPACK can also report
            # stagnation at a valid root, so check residuals for other statuses.
            residual = np.asarray(info["fvec"])
            if (not np.isfinite(result).all() or not np.isfinite(residual).all()
                    or (status != 1 and (abs(residual[0]) > 1e-8 or abs(residual[1]) > 1e-3))):
                raise ValueError("official navigation georeference failed: " + message)
            self.lat_ref, self.lon_ref = result
            self._navigation = RoutePlanner(4., 50., lat_ref=self.lat_ref, lon_ref=self.lon_ref)
            self._navigation.set_route(self._global_plan, True)
        pos = self._navigation.gps_to_location(np.asarray(gps[:2]))
        near, _ = self._navigation.run_step(pos)
        delta = np.array([near[0] - pos[0], -(near[1] - pos[1])])
        c, s = np.cos(compass), np.sin(compass)
        return np.array([[c, -s], [s, c]]) @ delta

    def run_step(self, input_data, timestamp, sensors=None, plant=False):
        if plant:
            raise ValueError("Teacher v4 does not expose a second plant control mode")
        compass = float(input_data["imu"][1][-1])
        if not math.isfinite(compass):
            raise ValueError("Teacher navigation IMU compass must be finite")
        target = self._navigation_target(input_data["GPS"][1], compass)
        frame = UniADControllerFrame(
            self._native_pid, float(input_data["SPEED"][1]["speed"]), target)
        try:
            observation = self._execution.step(
                {"imu": input_data["imu"]}, float(timestamp), GameTime.get_frame(), frame)
        except BaseException as error:
            try:
                self.destroy()
            except BaseException as cleanup_error:
                raise error from cleanup_error
            raise
        self._native_pid = frame.commit()
        self.metric_info[self.step] = self.get_metric_info()
        self._timeline.append(dict(agent_step=int(self.step), carla_elapsed_seconds=float(timestamp),
                                   timestamp_source="carla_elapsed_seconds"))
        if self.save_path is not None:
            (self.save_path / "metric_info.json").write_text(json.dumps(self.metric_info))
            (self.save_path / "frame_timeline_v1.json").write_text(json.dumps(self._timeline))
        return carla.VehicleControl(**observation.control)

    def destroy(self):
        if getattr(self, "_onsite_destroyed", False):
            return
        self._onsite_destroyed = True
        execution = getattr(self, "_execution", None)
        self._execution = None
        try:
            if execution is not None:
                execution.destroy()
        finally:
            super().destroy()
