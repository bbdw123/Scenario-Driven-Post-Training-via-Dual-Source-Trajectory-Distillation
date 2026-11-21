"""Lossless CARLA object primitives and per-frame coordinate evidence."""
from __future__ import annotations

import copy
import math
import numpy as np


def xyz(value):
    return [float(value.x), float(value.y), float(value.z)]


def rotation(value):
    return [float(value.pitch), float(value.roll), float(value.yaw)]


def box_record(box):
    import carla
    return {"transform": carla.Transform(box.location, box.rotation).get_matrix(),"center_local": xyz(box.location), "extent": xyz(box.extent),
            "rotation_pitch_roll_yaw": rotation(box.rotation)}


def preserve_optional_nonfinite(record):
    """Losslessly describe unavailable CARLA numeric primitives; never fill zero."""
    unavailable = {}
    def visit(value, path):
        if isinstance(value, np.ndarray):
            value = value.tolist()
        if isinstance(value, dict):
            return {key: visit(item, path + "/" + key) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [visit(item, path + "/" + str(index)) for index, item in enumerate(value)]
        if isinstance(value, (float, np.floating)) and not math.isfinite(value):
            unavailable[path] = "nan" if math.isnan(value) else ("+inf" if value > 0 else "-inf")
            return None
        return value
    result = visit(record, "")
    result["unavailable_numeric_fields"] = unavailable
    return result


def restore_nonfinite(record):
    """Reverse the explicit nonfinite transport without changing numeric facts."""
    result = copy.deepcopy(record)
    paths = result.pop("unavailable_numeric_fields", {})
    for pointer, kind in paths.items():
        parts = pointer.split("/")[1:]
        parent = result
        for part in parts[:-1]:
            parent = parent[int(part)] if isinstance(parent, list) else parent[part]
        key = int(parts[-1]) if isinstance(parent, list) else parts[-1]
        if parent[key] is not None or kind not in ("nan", "+inf", "-inf"):
            raise ValueError("invalid nonfinite numeric transport: " + pointer)
        parent[key] = float(kind)
    return result


def actor_records(world, frame, mapping):
    records = []
    for actor in world.get_actors():
        if actor.type_id.startswith("sensor."):
            continue
        pose = actor.get_transform()
        record = {
            "frame_id": frame, "object_id": "actor:" + str(actor.id),
            "actor_id": int(actor.id), "type_id": actor.type_id,
            "attributes": dict(actor.attributes), "semantic_tags": list(actor.semantic_tags),
            "official_mapped_class": mapping.get(actor.attributes.get("mesh_path", actor.type_id)),
            "world_transform": pose.get_matrix(), "world_inverse": pose.get_inverse_matrix(),
            "location": xyz(pose.location), "rotation_pitch_roll_yaw": rotation(pose.rotation),
            "velocity": xyz(actor.get_velocity()),
            "angular_velocity": xyz(actor.get_angular_velocity()),
            "acceleration": xyz(actor.get_acceleration()),
            "is_static": actor.type_id.startswith(("static.", "traffic.")),
            "bbox": box_record(actor.bounding_box) if hasattr(actor, "bounding_box") else None,
        }
        if actor.type_id.startswith("walker."):
            record["bones"] = [
                {"name": bone.name, "world": bone.world.get_matrix(),
                 "component": bone.component.get_matrix(), "relative": bone.relative.get_matrix()}
                for bone in actor.get_bones().bone_transforms]
        if hasattr(actor, "trigger_volume"):
            record["trigger_volume"] = box_record(actor.trigger_volume)
        records.append(preserve_optional_nonfinite(record))
    return records


def environment_records(world, carla):
    # Catalogue is static per loaded map: store once without distance/class pruning.
    return [{"object_id": "environment:" + str(obj.id), "name": obj.name,
             "semantic_type": str(obj.type), "world_transform": obj.transform.get_matrix(),
             "bbox_world": box_record(obj.bounding_box)}
            for obj in world.get_environment_objects(carla.CityObjectLabel.Any)]


def exact_calibration(ego, depth_frames, rgb_specs, utils, lidar2ego, frame, timestamp):
    ego2world = np.asarray(ego.get_transform().get_matrix(), dtype=np.float64)
    world2ego = np.asarray(ego.get_transform().get_inverse_matrix(), dtype=np.float64)
    # Virtual LiDAR: official B2D mount; explicitly not a collected point cloud.
    lidar2ego = np.asarray(lidar2ego, dtype=np.float64)
    ego2lidar = np.linalg.inv(lidar2ego)
    world2lidar = ego2lidar @ world2ego
    result = {"frame_id": frame, "timestamp": timestamp, "coordinate_system": "carla_left_handed",
              "lidar_is_virtual": True, "ego2world": ego2world.tolist(),
              "world2ego": world2ego.tolist(), "lidar2ego": lidar2ego.tolist(),
              "ego2lidar": ego2lidar.tolist(), "world2lidar": world2lidar.tolist(),
              "lidar2world": (ego2world @ lidar2ego).tolist(), "cameras": {}}
    for name, (_, transform) in depth_frames.items():
        spec = rgb_specs[name]
        camera2world = np.asarray(transform.get_matrix())
        world2cam = np.asarray(transform.get_inverse_matrix())
        cam2ego = world2ego @ camera2world
        intrinsic = utils.build_projection_matrix(spec["width"], spec["height"], fov=spec["fov"])
        lidar2cam_ue = world2cam @ ego2world @ lidar2ego
        # UE camera (x forward,y right,z up) -> image optical (z forward,x right,y down).
        ue2optical = np.array([[0,1,0,0],[0,0,-1,0],[1,0,0,0],[0,0,0,1]], dtype=float)
        lidar2cam = ue2optical @ lidar2cam_ue
        k4 = np.eye(4)
        k4[:3, :3] = intrinsic
        result["cameras"][name] = {
            "frame_id": frame, "width": spec["width"], "height": spec["height"], "fov": spec["fov"],
            "cam2ego": cam2ego.tolist(), "ego2cam": np.linalg.inv(cam2ego).tolist(),
            "world2cam": world2cam.tolist(), "cam2world": camera2world.tolist(),
            "intrinsic": intrinsic.tolist(), "lidar2cam": lidar2cam.tolist(),
            "lidar2img": (k4 @ lidar2cam).tolist(), "projection_frame": "virtual_lidar_carla_to_optical"}
    return result
