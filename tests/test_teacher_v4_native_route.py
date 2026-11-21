"""Native-map regression; run with the existing CARLA Python environment."""
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import numpy as np
import pytest


def test_native_junction_detour_and_initial_route_alignment(monkeypatch):
    carla = pytest.importorskip("carla")
    pytest.importorskip("privileged_route_planner")
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    from config import GlobalConfig
    from privileged_route_planner import PrivilegedRoutePlanner
    from src.onsite_common.teacher.v4.control_backend.shadow import (
        _read_only_initialize, _shift_static_obstacle_route)

    root = Path(__file__).resolve().parents[1]
    map_path = root / "data/raw/posttraining_v1/maps/abf177bcd9b66cfefb7ac4919f6456815f1384f4229f1343c8a6a90bbb7713c9.xodr"
    if not map_path.is_file():
        pytest.skip("native Town03 map asset is not installed")
    world_map = carla.Map("Town03", map_path.read_text())
    global_planner = GlobalRoutePlanner(world_map, 1.0)
    source = root / "third_party/official/competition/onsite-train-test-integration/leaderboard/data/partB.xml"
    route_xml = ET.parse(source).find("route[@id='6605']")
    locations = [carla.Location(**{key: float(value) for key, value in node.attrib.items()})
                 for node in route_xml.find("waypoints")]
    route = []
    for start, end in zip(locations, locations[1:]):
        route.extend((wp.transform, cmd) for wp, cmd in global_planner.trace_route(start, end))

    class Actors(list):
        def filter(self, pattern):
            return []

    world = SimpleNamespace(get_settings=lambda: SimpleNamespace(synchronous_mode=True),
                            get_actors=lambda: Actors(),
                            get_traffic_lights_from_waypoint=lambda *args: [])

    def actor(location, yaw):
        return SimpleNamespace(
            get_location=lambda: location, get_world=lambda: world,
            get_transform=lambda: carla.Transform(location, carla.Rotation(yaw=yaw)),
            bounding_box=carla.BoundingBox(carla.Location(), carla.Vector3D(x=2.4, y=1.0, z=.8)))

    ego = actor(locations[0], 178.7)
    agent = SimpleNamespace(org_dense_route_world_coord=route, world_map=world_map,
                            config=GlobalConfig(), save_path=None,
                            _global_plan_world_coord=route)
    dependencies = {
        "CarlaDataProvider": SimpleNamespace(get_hero_actor=lambda: ego),
        "PrivilegedRoutePlanner": PrivilegedRoutePlanner,
        "RoutePlanner": lambda *args: SimpleNamespace(set_route=lambda route: None),
    }
    _read_only_initialize(agent, None, dependencies)
    planner = agent._waypoint_planner
    ego_xyz = np.array([locations[0].x, locations[0].y, locations[0].z])
    assert np.linalg.norm(planner.route_points[planner.route_index] - ego_xyz) < .2
    assert planner.last_route_index == planner.route_index
    obstacle = actor(carla.Location(x=-59.3, y=131.8, z=0), 178.7)
    index = planner.get_closest_route_index(planner.route_index, obstacle.get_location())
    base = planner.route_points.copy()
    assert _shift_static_obstacle_route(agent, obstacle, index, "left", 30.0)
    assert np.linalg.norm(planner.route_points[index, :2] - base[index, :2]) > 3.0
    assert np.max(np.linalg.norm(np.diff(planner.route_points, axis=0), axis=1)) < .2
    np.testing.assert_array_equal(planner.original_route_points, base)

    # A stopped vehicle upstream of the broken car must also be inside the
    # body-safe borrowed-lane segment on this real route geometry.
    queue = actor(carla.Location(x=-50.14, y=131.8, z=0), 178.7)
    planner.route_points[:] = base
    assert _shift_static_obstacle_route(
        agent, obstacle, index, "left", 30.0, (obstacle, queue))
    queue_index = planner.get_closest_route_index(
        planner.route_index, queue.get_location())
    assert np.linalg.norm(
        planner.route_points[queue_index, :2] - base[queue_index, :2]) > 3.0

    # Use the native stop line and full executed body, not a straight-distance proxy.
    from src.onsite_common.teacher.v4.control_backend.shadow import _detour_stop_line
    from src.onsite_common.teacher.takeover import _signal_stop_waypoints
    light = SimpleNamespace(
        id=9, get_state=lambda: SimpleNamespace(name="Green"),
        get_stop_waypoints=lambda: [world_map.get_waypoint(carla.Location(x=-59.93, y=131.49))])
    stop = _signal_stop_waypoints(light)[0]
    stop_xyz = np.array([stop.transform.location.x, stop.transform.location.y, stop.transform.location.z])
    stop_index = int(np.argmin(np.linalg.norm(planner.original_route_points - stop_xyz, axis=1)))
    from src.onsite_common.teacher.v4.control_backend.shadow import _detour_signal
    stop_wp = world_map.get_waypoint(obstacle.get_location())
    from src.onsite_common.teacher.v4.control_backend.planning import initialize_route_signals
    initialize_route_signals(planner, SimpleNamespace(get_traffic_lights_from_waypoint=lambda *_: [light]))
    agent._onsite_detour_signal = _detour_signal(
        agent, planner.route_index, len(planner.route_points) - 1,
        stop_wp, stop_wp.get_left_lane(), "left")
    point, forward = _detour_stop_line(agent)
    gate = agent._onsite_detour_signal[0]
    assert gate.light is light and gate.lateral_min < -3. and gate.lateral_max > 1.
    np.testing.assert_allclose(point, stop_xyz[:2])
    assert np.linalg.norm(forward) == pytest.approx(1.)


def test_standalone_teacher_navigation_matches_original_on_native_map():
    carla = pytest.importorskip("carla")
    pytest.importorskip("autopilot")
    from src.onsite_uniad.collection.teacher_agent import OfficialTeacherV4Agent
    from Bench2DriveZoo.team_code.planner import RoutePlanner
    root = Path(__file__).resolve().parents[1]
    path = root / "data/raw/posttraining_v1/maps/abf177bcd9b66cfefb7ac4919f6456815f1384f4229f1343c8a6a90bbb7713c9.xodr"
    if not path.is_file():
        pytest.skip("native Town03 map asset is not installed")
    world_map = carla.Map("Town03", path.read_text())
    points = [carla.Location(x=-20.-i*2., y=130.) for i in range(10)]
    command = SimpleNamespace(value=4)
    agent = object.__new__(OfficialTeacherV4Agent)
    agent._global_plan_world_coord = [(carla.Transform(loc), command) for loc in points]
    agent._global_plan = []
    for location in points:
        gps = world_map.transform_to_geolocation(location)
        agent._global_plan.append((dict(lat=gps.latitude, lon=gps.longitude), command))
    for compass in (0., .7, 2.4, 4.7):
        agent._navigation = None
        first = agent._global_plan[0][0]
        gps = np.array([first["lat"], first["lon"]])
        actual = agent._navigation_target(gps, compass)
        oracle = RoutePlanner(4., 50., lat_ref=agent.lat_ref, lon_ref=agent.lon_ref)
        oracle.set_route(agent._global_plan, True)
        position = oracle.gps_to_location(gps)
        near, _ = oracle.run_step(position)
        delta = np.array([near[0]-position[0], -(near[1]-position[1])])
        c, s = np.cos(compass), np.sin(compass)
        expected = np.array([[c, -s], [s, c]]) @ delta
        np.testing.assert_array_equal(actual, expected)

def test_teacher_hazard_forecast_uses_native_pid_without_old_controllers():
    carla = pytest.importorskip("carla")
    pytest.importorskip("autopilot")
    from config import GlobalConfig
    from kinematic_bicycle_model import KinematicBicycleModel
    from src.onsite_uniad.collection.teacher_agent import OfficialTeacherV4Agent
    from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame
    from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController
    from src.onsite_common.teacher.takeover import SignalStopLine

    agent = object.__new__(OfficialTeacherV4Agent)
    agent.config = GlobalConfig()
    agent.ego_model = KinematicBicycleModel(agent.config)
    agent._onsite_controller = UniADControllerFrame(PIDController(), 2., [.2, 12.])
    box = carla.BoundingBox(carla.Location(x=.2, y=.1, z=.3),
                           carla.Vector3D(x=2.4, y=1., z=.8))
    agent._vehicle = SimpleNamespace(bounding_box=box)
    transform = carla.Transform(carla.Location(x=10., y=20., z=1.),
                                carla.Rotation(yaw=90.))
    route = np.array([[10., 18., 1.], [10., 30., 1.], [10., 50., 1.]])
    before = agent._onsite_controller.record()
    boxes = agent.forecast_ego_agent(transform, 2., 40, 3., route)
    assert len(boxes) == 40
    assert boxes[-1].location.y > boxes[0].location.y > 20.
    assert all(abs(b.location.x - 9.9) < .1 for b in boxes)
    assert all(abs(b.location.z - 1.3) < 1e-6 for b in boxes)
    assert agent._onsite_controller.record() == before
    assert not hasattr(agent, "_turn_controller")
    assert not hasattr(agent, "_longitudinal_controller")


def test_native_execution_search_rolls_forward_safely_with_same_pid():
    """A short straight approach cannot exempt a stationary vehicle ahead."""
    carla = pytest.importorskip("carla")
    pytest.importorskip("kinematic_bicycle_model")
    from config import GlobalConfig
    from kinematic_bicycle_model import KinematicBicycleModel
    from src.onsite_common.teacher.v4.control_backend.shadow import _select_safe_execution
    from src.onsite_common.teacher.v4.control_backend.planning import execution_blocker
    from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame
    from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController
    from src.onsite_common.teacher.takeover import SignalStopLine
    config = GlobalConfig()
    model = KinematicBicycleModel(config)
    position = np.zeros(3)
    heading, speed = 0., np.array([1.5])
    box = carla.BoundingBox(carla.Location(), carla.Vector3D(x=2., y=1., z=.8))
    ego = SimpleNamespace(
        id=1, type_id="vehicle.ego", bounding_box=box,
        get_location=lambda: carla.Location(x=float(position[0]), y=float(position[1])),
        get_transform=lambda: carla.Transform(
            carla.Location(x=float(position[0]), y=float(position[1])),
            carla.Rotation(yaw=float(np.degrees(np.asarray(heading).reshape(-1)[0])))),
        get_traffic_light=lambda: None)
    obstacle = SimpleNamespace(
        id=2, type_id="vehicle.stationary", bounding_box=box,
        get_location=lambda: carla.Location(x=12.),
        get_transform=lambda: carla.Transform(carla.Location(x=12.)),
        get_velocity=lambda: carla.Vector3D())
    agent = SimpleNamespace(
        _vehicle=ego, _world=SimpleNamespace(get_actors=lambda: [ego, obstacle]),
        world_map=SimpleNamespace(get_waypoint=lambda *args, **kwargs: object()),
        config=config, ego_model=model, target_speed=5.,
        _onsite_planning_config=SimpleNamespace(max_acceleration_mps2=2.5, max_deceleration_mps2=5.),
        _onsite_static_obstacle_ids={2}, _onsite_detour_end_index=100,
        _waypoint_planner=SimpleNamespace(route_index=0, _onsite_route_signals=()))
    pid, selected, reductions = PIDController(), 1.5, 0
    controls = []
    for _ in range(40):
        frame = UniADControllerFrame(pid, float(np.asarray(speed).reshape(-1)[0]),
                                     [0., 100. - position[0]])
        before = frame.record()
        route = np.array([[0., 0.], [100. - position[0], 0.]])
        requested = min(5., selected + 2.5 * .05)
        trajectory, selected, blocker = _select_safe_execution(
            agent, frame, route, requested)
        assert blocker is None and selected > 0
        assert frame.record() == before
        reductions += selected < requested - 1e-9
        assert execution_blocker(agent, frame.forecast(route, selected, model,
                                                       replan_every=2)) is None
        control = frame.select(trajectory)
        pid = frame.commit()
        controls.append(control)
        position, heading, speed = model.forecast_ego_vehicle(
            position, heading, speed,
            np.array([control["steer"], control["throttle"], control["brake"]]))
        assert position[0] + 4.2 < 12.
    assert reductions > 0
    assert position[0] > 3.
    assert sum(control["throttle"] > 0 for control in controls) > 10


@pytest.mark.parametrize("state", ["Red", "Green"])
def test_native_signal_approach_starts_from_zero_under_short_green_or_red(state):
    carla = pytest.importorskip("carla")
    pytest.importorskip("kinematic_bicycle_model")
    from config import GlobalConfig
    from kinematic_bicycle_model import KinematicBicycleModel
    from src.onsite_common.teacher.v4.control_backend.shadow import (
        _select_safe_execution, _detour_entry_signal)
    from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame
    from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController
    from src.onsite_common.teacher.takeover import SignalStopLine
    config = GlobalConfig()
    model = KinematicBicycleModel(config)
    position, heading, speed = np.zeros(3), 0., np.array([0.])
    box = carla.BoundingBox(carla.Location(), carla.Vector3D(x=2., y=1., z=.8))
    ego = SimpleNamespace(
        id=1, type_id="vehicle.ego", bounding_box=box,
        get_location=lambda: carla.Location(x=float(position[0]), y=float(position[1])),
        get_transform=lambda: carla.Transform(
            carla.Location(x=float(position[0]), y=float(position[1])),
            carla.Rotation(yaw=float(np.degrees(np.asarray(heading).reshape(-1)[0])))),
        get_traffic_light=lambda: None)
    stop = SimpleNamespace(road_id=1, lane_id=1, lane_width=3.5, is_junction=True,
                           transform=carla.Transform(carla.Location(x=30.)))
    light = SimpleNamespace(
        id=9, get_stop_waypoints=lambda: [stop], get_state=lambda: SimpleNamespace(name=state),
        is_frozen=lambda: False, get_green_time=lambda: 10., get_elapsed_time=lambda: 9.5)
    base = np.column_stack((np.arange(-10., 60.1, .1), np.zeros((701, 2))))
    planner = SimpleNamespace(original_route_points=base, route_points=base.copy(),
                              route_index=100, points_per_meter=10,
                              route_waypoints=[stop] * len(base), speed_limits=np.full(len(base), 10.))
    agent = SimpleNamespace(
        _vehicle=ego, _world=SimpleNamespace(get_actors=lambda: [ego]),
        world_map=SimpleNamespace(get_waypoint=lambda *args, **kwargs: object()),
        config=config, ego_model=model, target_speed=5., _waypoint_planner=planner,
        _onsite_detour_signal=(SignalStopLine(light, (30., 0.), (1., 0.), -1.75, 5.25), 400),
        _onsite_planning_config=SimpleNamespace(max_acceleration_mps2=2.5, max_deceleration_mps2=5.))
    from src.onsite_common.teacher.v4.control_backend.planning import initialize_route_signals
    planner.ego_vehicles_route_point_search_distance = 40
    initialize_route_signals(planner, SimpleNamespace(get_traffic_lights_from_waypoint=lambda *_: [light]))
    pid, selected, controls = PIDController(), 0., []
    for tick in range(24):
        frame = UniADControllerFrame(pid, float(np.asarray(speed).reshape(-1)[0]),
                                     [0., 100. - position[0]])
        agent._onsite_controller = frame
        planner.route_index = int(np.argmin(abs(base[:, 0] - position[0])))
        route = np.array([[0., 0.], [100. - position[0], 0.]])
        requested = min(5., selected + 2.5 * .05)
        assert _detour_entry_signal(agent) is light
        before = frame.record()
        trajectory, selected, blocker = _select_safe_execution(agent, frame, route, requested)
        assert blocker is None and selected > 0
        assert frame.record() == before
        if tick == 0:
            assert selected == pytest.approx(.125)
        control = frame.select(trajectory)
        controls.append(control)
        pid = frame.commit()
        position, heading, speed = model.forecast_ego_vehicle(
            position, heading, speed,
            np.array([control["steer"], control["throttle"], control["brake"]]))
    assert position[0] > .5
    assert any(control["throttle"] > 0 and control["brake"] == 0 for control in controls)
    assert abs(position[1]) < .01


def test_native_boundary_start_ramps_through_green_with_live_pid_history():
    carla = pytest.importorskip("carla")
    pytest.importorskip("kinematic_bicycle_model")
    from config import GlobalConfig
    from kinematic_bicycle_model import KinematicBicycleModel
    from src.onsite_common.teacher.v4.control_backend.shadow import (
        _select_safe_execution, _signal_approach_blocker, _signal_clearance_blocker)
    from src.onsite_uniad.collection.trajectory_control import UniADControllerFrame
    from third_party.upstream.Bench2DriveZoo.team_code.pid_controller import PIDController
    from src.onsite_common.teacher.takeover import SignalStopLine
    config, elapsed = GlobalConfig(), [0.]
    model = KinematicBicycleModel(config)
    position, heading, speed = np.array([0., .5, 0.]), 0., np.array([0.])
    box = carla.BoundingBox(carla.Location(), carla.Vector3D(x=2., y=1., z=.8))
    ego = SimpleNamespace(
        id=1, type_id="vehicle.ego", bounding_box=box,
        get_location=lambda: carla.Location(x=float(position[0]), y=float(position[1])),
        get_transform=lambda: carla.Transform(
            carla.Location(x=float(position[0]), y=float(position[1])),
            carla.Rotation(yaw=float(np.degrees(np.asarray(heading).reshape(-1)[0])))),
        get_traffic_light=lambda: None)
    stop = SimpleNamespace(road_id=1, lane_id=1, lane_width=3.5, is_junction=True,
                           transform=carla.Transform(carla.Location(x=30.)))
    light = SimpleNamespace(
        id=9, get_stop_waypoints=lambda: [stop], get_state=lambda: SimpleNamespace(name="Green"),
        is_frozen=lambda: False, get_green_time=lambda: 10., get_elapsed_time=lambda: elapsed[0])
    base = np.column_stack((np.arange(-10., 100.1, .1), np.zeros((1101, 2))))
    planner = SimpleNamespace(original_route_points=base, route_points=base.copy(),
                              route_index=100, points_per_meter=10,
                              route_waypoints=[stop] * len(base), speed_limits=np.full(len(base), 10.))
    agent = SimpleNamespace(
        _vehicle=ego, _world=SimpleNamespace(get_actors=lambda: [ego]),
        world_map=SimpleNamespace(get_waypoint=lambda *args, **kwargs: object()),
        config=config, ego_model=model, target_speed=5., _waypoint_planner=planner,
        _onsite_detour_signal=(SignalStopLine(light, (30., 0.), (1., 0.), -1.75, 5.25), 400),
        _onsite_planning_config=SimpleNamespace(max_acceleration_mps2=2.5, max_deceleration_mps2=5.))
    private_route = np.array([[0., .5], [5., 2.5], [100., 2.5]])
    navigation = np.array([100., 15.])
    from src.onsite_common.teacher.v4.control_backend.planning import initialize_route_signals
    planner.ego_vehicles_route_point_search_distance = 40
    initialize_route_signals(planner, SimpleNamespace(get_traffic_lights_from_waypoint=lambda *_: [light]))
    pid, selected, controls = PIDController(), .38, []
    for tick in range(50):
        yaw = float(np.asarray(heading).reshape(-1)[0])
        c, sn = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -sn], [sn, c]])
        local_route = (private_route - position[:2]) @ rotation
        local_nav = (navigation - position[:2]) @ rotation
        frame = UniADControllerFrame(pid, float(np.asarray(speed).reshape(-1)[0]), local_nav[::-1])
        agent._onsite_controller = frame
        planner.route_index = int(np.argmin(abs(base[:, 0] - position[0])))
        requested = min(5., selected + 2.5 * .05)
        if tick == 0:
            old_constant = frame.forecast(local_route, requested, model, steps=120,
                                          replan_every=2, stop_after_steps=60)
            assert _signal_approach_blocker(agent, old_constant) == "signal_approach_lane_boundary"
            low_cap = frame.forecast(local_route, .6, model, steps=198, replan_every=2,
                                     initial_command_speed=requested, acceleration=2.5, deceleration=5.)
            assert _signal_clearance_blocker(agent, low_cap) == "signal_not_cleared"
        before = frame.record()
        trajectory, selected, blocker = _select_safe_execution(agent, frame, local_route, requested)
        assert blocker is None and selected >= requested - 1e-9
        assert frame.record() == before
        control = frame.select(trajectory)
        controls.append(control)
        pid = frame.commit()
        position, heading, speed = model.forecast_ego_vehicle(
            position, heading, speed,
            np.array([control["steer"], control["throttle"], control["brake"]]))
        elapsed[0] += .05
    assert position[0] > 4. and position[1] > .75
    assert selected > 3.
    assert sum(control["throttle"] > 0 and control["brake"] == 0 for control in controls) > 30
