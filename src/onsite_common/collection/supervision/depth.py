"""Bounded, exact-frame CARLA depth sidecar. Does not tick or control the world."""
from __future__ import annotations

from collections import deque
from threading import Condition
import time
import numpy as np


class ExactFrameBuffer:
    def __init__(self, capacity):
        if capacity < 2:
            raise ValueError("depth queue capacity must be >= 2")
        self.capacity = capacity
        self.frames = deque()
        self.condition = Condition()
        self.last_received = None

    def put(self, measurement):
        with self.condition:
            frame = int(measurement.frame)
            if self.last_received is not None and frame <= self.last_received:
                return  # CARLA startup/repeated callback; never substitutes a frame.
            self.last_received = frame
            self.frames.append(measurement)
            while len(self.frames) > self.capacity:
                self.frames.popleft()
            self.condition.notify_all()

    def take(self, frame, timeout):
        deadline = time.monotonic() + timeout
        with self.condition:
            while True:
                while self.frames and self.frames[0].frame < frame:
                    self.frames.popleft()
                if self.frames:
                    measurement = self.frames[0]
                    if measurement.frame > frame:
                        raise RuntimeError("depth frame missing: requested {}, next {}".format(
                            frame, measurement.frame))
                    return self.frames.popleft()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("depth frame {} did not arrive".format(frame))
                self.condition.wait(remaining)


class DepthSidecar:
    def __init__(self, world, ego, camera_specs, official, options):
        self.sensors = {}
        self.buffers = {}
        self.options = options
        manager = official.Env_Manager()
        try:
            for camera, rgb in camera_specs.items():
                spec = dict(rgb, type="sensor.camera.depth", id=camera + "_DEPTH")
                type_id, _, transform, attributes = manager._preprocess_sensor_spec(spec)
                blueprint = world.get_blueprint_library().find(type_id)
                for key, value in attributes.items():
                    blueprint.set_attribute(key, str(value))
                blueprint.set_attribute("sensor_tick", str(1.0 / options["depth_hz"]))
                sensor = world.spawn_actor(blueprint, transform, attach_to=ego)
                self.sensors[camera] = sensor
                buffer = ExactFrameBuffer(options["queue_frames"])
                self.buffers[camera] = buffer
                sensor.listen(buffer.put)
        except Exception:
            self.close()
            raise

    def capture(self, frame, timestamp):
        result = {}
        for camera, buffer in self.buffers.items():
            image = buffer.take(frame, self.options["timeout_seconds"])
            if abs(float(image.timestamp) - timestamp) > 1e-5:
                raise RuntimeError("depth timestamp disagrees with RGB/world: " + camera)
            packed = np.frombuffer(image.raw_data, dtype=np.uint8).reshape(
                image.height, image.width, 4)[:, :, :3].copy()
            result[camera] = (packed, image.transform)
        return result

    def close(self):
        errors = []
        for sensor in self.sensors.values():
            try:
                if sensor.is_alive:
                    if sensor.is_listening:
                        sensor.stop()
                    sensor.destroy()
            except RuntimeError as exc:
                errors.append(str(exc))
        self.sensors.clear()
        if errors:
            raise RuntimeError("depth sensor cleanup failed: " + "; ".join(errors))
