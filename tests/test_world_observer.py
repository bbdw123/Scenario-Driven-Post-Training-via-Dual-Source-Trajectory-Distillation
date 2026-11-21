"""Model-neutral CARLA world observer contract and no-mutation tests."""
from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

from src.onsite_common.collection.observations.world_observer import CarlaWorldObserver
from src.onsite_common.data_contract.raw.map_assets import validate_opendrive_reference
from src.onsite_common.data_contract.raw.episode import REQUIRED, validate_episode_manifest


class Vec:
    def __init__(self, x=0.0, y=0.0, z=0.0):
        self.x, self.y, self.z = x, y, z


class Rot:
    def __init__(self, yaw=0.0):
        self.roll, self.pitch, self.yaw = 0.0, 0.0, yaw


class Transform:
    def __init__(self, x=0.0, y=0.0, yaw=0.0):
        self.location, self.rotation = Vec(x, y), Rot(yaw)


class Box:
    def __init__(self, extent_x=2.0):
        self.location = Vec()
        self.rotation = Rot()
        self.extent = Vec(extent_x, 0.8, 0.7)


class Waypoint:
    road_id, lane_id, section_id, junction_id = 10, -1, 2, 0

    def __init__(self, x=0.0):
        self.transform = Transform(x)


class Map:
    name = "Town12"

    def __init__(self):
        self.opendrive_calls = 0

    def get_waypoint(self, _location, project_to_road):
        assert project_to_road is False
        return Waypoint()

    def to_opendrive(self):
        self.opendrive_calls += 1
        return "<OpenDRIVE town='Town12'/>"


class Light:
    id, type_id = 10, "traffic.traffic_light"

    def __init__(self):
        self.trigger_volume = Box()
        self.transform_calls = 0

    def get_state(self):
        class State:
            name = "Green"
        return State()

    def get_transform(self):
        self.transform_calls += 1
        return Transform(20.0)


class Actor:
    def __init__(self, actor_id, type_id, x, extent_x=2.0):
        self.id, self.type_id, self.x = actor_id, type_id, x
        self.bounding_box = Box(extent_x)
        self.world = None
        self.affecting_light = None

    def get_transform(self):
        return Transform(self.x)

    def get_location(self):
        return Vec(self.x)

    def get_velocity(self):
        return Vec(4.0)

    def get_acceleration(self):
        return Vec(0.1)

    def get_angular_velocity(self):
        return Vec()

    def get_traffic_light(self):
        return self.affecting_light

    def apply_control(self, _control):
        raise AssertionError("observer must not control actors")


class Timestamp:
    elapsed_seconds = 12.5


class Snapshot:
    frame, timestamp = 1250, Timestamp()


class World:
    def __init__(self, actors, carla_map=None):
        self.actors = actors
        self.map = Map() if carla_map is None else carla_map
        self.snapshot_calls = 0
        self.actor_calls = 0

    def get_snapshot(self):
        self.snapshot_calls += 1
        return Snapshot()

    def get_actors(self):
        self.actor_calls += 1
        return list(self.actors)

    def get_map(self):
        return self.map

    def tick(self):
        raise AssertionError("observer must not advance CARLA")

    def apply_settings(self, _settings):
        raise AssertionError("observer must not mutate CARLA")


def _world():
    ego = Actor(1, "vehicle.ego", 0.0)
    walker = Actor(2, "walker.pedestrian.0001", 6.0, 0.4)
    light = Light()
    ego.affecting_light = light
    world = World([light, walker, ego])
    return world, ego


def test_captures_20hz_actor_traffic_route_and_map_without_mutation():
    world, ego = _world()
    route_plan = [(Waypoint(0.0), 4), (Waypoint(10.0), 4)]
    observer = CarlaWorldObserver(
        world, ego, route_plan=route_plan, carla_version="0.9.15")
    first = observer.observe(world_frame=1250, carla_elapsed_seconds=12.5)
    second = observer.observe(world_frame=1250, carla_elapsed_seconds=12.5)
    assert first.unavailable == {}
    assert first.actor_state["world_frame"] == 1250
    assert [item["actor_id"] for item in first.actor_state["actors"]] == [1, 2]
    assert first.actor_state["actors"][0]["is_ego"] is True
    assert first.actor_state["actors"][1]["road_id"] == 10
    assert first.actor_state["actors"][1]["lane_id"] == -1
    assert first.traffic_control["lights"][0]["state"] == "green"
    assert first.traffic_control["lights"][0]["affects_ego"] is True
    assert first.traffic_control["lights"][0]["trigger_volume"]["extent"]["x"] == 2.0
    assert first.route_geometry["waypoint_xyz"].shape == (2, 3)
    assert first.route_geometry["lane_id"].tolist() == [-1, -1]
    assert first.route_geometry["command"].tolist() == [4, 4]
    assert first.route_geometry["waypoint_xyz"].dtype == np.float64
    assert first.map_reference["map_name"] == "Town12"
    assert first.map_reference["opendrive_sha256"] == hashlib.sha256(
        b"<OpenDRIVE town='Town12'/>").hexdigest()
    assert second.map_reference == first.map_reference
    assert first.traffic_static[0]["traffic_light_id"] == 10
    assert first.traffic_static == second.traffic_static
    light = next(actor for actor in world.actors if actor.type_id.startswith("traffic.traffic_light"))
    assert light.transform_calls == 1
    assert world.map.opendrive_calls == 1
    assert world.snapshot_calls == world.actor_calls == 2


def test_missing_route_and_map_are_explicit_not_guessed():
    world, ego = _world()
    world.map = None
    observer = CarlaWorldObserver(world, ego)
    result = observer.observe(world_frame=1250, carla_elapsed_seconds=12.5)
    assert result.route_geometry is None
    assert result.map_reference is None
    assert result.unavailable["route_geometry"] == "official route plan not supplied"
    assert result.unavailable["map_reference"] == "CARLA world map API unavailable"
    assert all(actor["lane_association_available"] is False
               and "road_id" not in actor for actor in result.actor_state["actors"])


def test_unidentified_light_is_unknown_not_false():
    world, ego = _world()
    ego.affecting_light = None
    result = CarlaWorldObserver(world, ego).observe(
        world_frame=1250, carla_elapsed_seconds=12.5)
    light = result.traffic_control["lights"][0]
    assert light["affects_ego_available"] is False
    assert light["affects_ego"] is None
    assert light["affects_ego_unavailable_reason"]


def test_invalid_actor_does_not_become_partial_production_gt():
    world, ego = _world()
    ego.bounding_box.extent.x = float("nan")
    result = CarlaWorldObserver(world, ego).observe(
        world_frame=1250, carla_elapsed_seconds=12.5)
    assert result.actor_state is None
    assert "finite" in result.unavailable["actor_state"]
    assert result.traffic_control is not None


def test_wrong_world_frame_time_or_route_command_fails_closed():
    world, ego = _world()
    observer = CarlaWorldObserver(
        world, ego, route_plan=[(Waypoint(0.0), 4), (Waypoint(10.0), "unknown")])
    assert observer.observe(world_frame=1250, carla_elapsed_seconds=12.5).route_geometry is None
    with pytest.raises(ValueError, match="snapshot differs"):
        observer.observe(world_frame=1251, carla_elapsed_seconds=12.5)
    with pytest.raises(ValueError, match="snapshot differs"):
        observer.observe(world_frame=1250, carla_elapsed_seconds=12.6)


def test_carla_transform_method_and_no_junction_sentinel_are_supported():
    world, ego = _world()
    class CarlaTransformLike(Transform):
        def transform(self, _point):
            raise AssertionError("route observer must use pose, not vector-transform method")
    world.map.get_waypoint = lambda location, project_to_road=False: Waypoint(location.x)
    Waypoint.junction_id = -1
    try:
        observer = CarlaWorldObserver(
            world, ego, route_plan=[(CarlaTransformLike(0.0), 4),
                                    (CarlaTransformLike(10.0), 4)])
        result = observer.observe(world_frame=1250, carla_elapsed_seconds=12.5)
        assert result.route_geometry["waypoint_xyz"][:, 0].tolist() == [0.0, 10.0]
        assert result.actor_state is not None
        assert all(actor["junction_id_available"] is False for actor in result.actor_state["actors"])
        assert all("junction_id" not in actor for actor in result.actor_state["actors"])
    finally:
        Waypoint.junction_id = 0


def test_opendrive_is_stored_once_by_sha_and_reference_is_verified(tmp_path):
    raw_root = tmp_path / "posttraining_v1"
    world, ego = _world()
    first = CarlaWorldObserver(world, ego,
                               map_asset_root=raw_root).observe(
        world_frame=1250, carla_elapsed_seconds=12.5)
    reference = first.map_reference
    assert reference["opendrive_asset"] == (
        "maps/{}.xodr".format(reference["opendrive_sha256"]))
    asset = validate_opendrive_reference(raw_root, reference)
    assert asset.read_text() == "<OpenDRIVE town='Town12'/>"
    second = CarlaWorldObserver(world, ego,
                                map_asset_root=raw_root).observe(
        world_frame=1250, carla_elapsed_seconds=12.5)
    assert second.map_reference == reference
    assert list((raw_root / "maps").glob("*.xodr")) == [asset]


def test_tampered_or_missing_opendrive_asset_fails_validation(tmp_path):
    raw_root = tmp_path / "posttraining_v1"
    world, ego = _world()
    reference = CarlaWorldObserver(world, ego, map_asset_root=raw_root).observe(
        world_frame=1250, carla_elapsed_seconds=12.5).map_reference
    asset = validate_opendrive_reference(raw_root, reference)
    asset.write_text("corrupted")
    with pytest.raises(ValueError, match="(size|SHA-256) mismatch"):
        validate_opendrive_reference(raw_root, reference)
    with pytest.raises(ValueError, match="(size|SHA-256) mismatch"):
        from src.onsite_common.data_contract.raw.map_assets import store_opendrive
        store_opendrive(raw_root, "<OpenDRIVE town='Town12'/>")
    with pytest.raises(RuntimeError, match="OpenDRIVE map asset integrity failure"):
        CarlaWorldObserver(world, ego, map_asset_root=raw_root)
    asset.unlink()
    with pytest.raises(ValueError, match="missing"):
        validate_opendrive_reference(raw_root, reference)


def test_new_episode_manifest_verifies_external_map_asset(tmp_path):
    raw_root = tmp_path / "posttraining_v1"
    world, ego = _world()
    reference = CarlaWorldObserver(world, ego, map_asset_root=raw_root).observe(
        world_frame=1250, carla_elapsed_seconds=12.5).map_reference
    episode = raw_root / "episodes" / "map_test"
    episode.mkdir(parents=True)
    metadata = {section: {key: "test" for key in keys}
                for section, keys in REQUIRED.items()}
    metadata["identity"]["episode_id"] = "map_test"
    metadata["schema"]["posttraining_schema"] = "posttraining_v1"
    metadata["runtime"]["map_reference"] = reference
    payload = json.dumps(metadata).encode()
    (episode / "episode.json").write_bytes(payload)
    manifest = {"schema_version": "posttraining_v1", "status": "complete",
                "episode_id": "map_test", "files": [{
                    "file": "episode.json", "size": len(payload),
                    "sha256": hashlib.sha256(payload).hexdigest()}]}
    (episode / "manifest.json").write_text(json.dumps(manifest))
    assert validate_episode_manifest(episode)["episode_id"] == "map_test"
    asset = validate_opendrive_reference(raw_root, reference)
    asset.write_text("bad map")
    with pytest.raises(ValueError, match="OpenDRIVE asset .* mismatch"):
        validate_episode_manifest(episode)
