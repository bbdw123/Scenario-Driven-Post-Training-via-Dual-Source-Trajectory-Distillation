"""Teacher signals share finite native stop lines with execution and takeover."""
from types import SimpleNamespace as NS
import math

import numpy as np
import pytest

from src.onsite_common.teacher.takeover import SignalStopLine
from src.onsite_common.teacher.v4.control_backend.planning import (
    initialize_route_signals, current_route_signal)


def _fixture(angle=0., translation=(0., 0.), *, loop=False):
    yaw = math.radians(angle)
    rotation = np.array([[math.cos(yaw), -math.sin(yaw)],
                         [math.sin(yaw), math.cos(yaw)]])
    origin = np.array(translation)

    def position(x, y=0.):
        point = origin + rotation @ [x, y]
        return NS(x=float(point[0]), y=float(point[1]), z=0.)

    def waypoint(x, y=0., road=7, lane=1):
        return NS(road_id=road, lane_id=lane, lane_width=3.5,
                  is_junction=False, s=x,
                  transform=NS(location=position(x, y), rotation=NS(yaw=angle)),
                  next=lambda _: [NS(is_junction=True)])

    def light(identifier, x):
        result = NS(id=identifier, state="Red", get_stop_waypoints=lambda: [waypoint(x)])
        result.get_state = lambda: result.state
        return result

    lights = [light(10, 20.), light(20, 40.)]
    points = np.column_stack([np.arange(0., 61., .1), np.zeros(610)])
    if loop:
        points = np.vstack([
            np.column_stack([np.arange(0., 51., .1), np.zeros(510)]),
            np.column_stack([np.full(100, 50.9), np.arange(.1, 10.1, .1)]),
            np.column_stack([np.arange(508, -1, -1) / 10., np.full(509, 10.)]),
            np.column_stack([np.zeros(99), np.arange(9.9, 0., -.1)]),
            np.column_stack([np.arange(0., 51., .1), np.zeros(510)])])
        keep = np.r_[True, np.linalg.norm(np.diff(points, axis=0), axis=1) > 1e-8]
        points = points[keep]
    world_xy = points @ rotation.T + origin
    waypoints = [waypoint(x, y, road=7 if abs(y) < 1e-6 else 8) for x, y in points]

    def discover(wp, radius):
        assert radius == 5.
        # Deliberately associate downstream points, reproducing Garage's old
        # query-boundary problem without making those points the stop line.
        p = (np.array([wp.transform.location.x, wp.transform.location.y]) - origin) @ rotation
        return [light for light, x in zip(lights, [20., 40.])
                if abs(p[1]) < 1e-6 and x + 1. < p[0] < x + 6.]

    planner = NS(original_route_points=np.column_stack([world_xy, np.zeros(len(points))]),
                 route_waypoints=waypoints, points_per_meter=10.,
                 ego_vehicles_route_point_search_distance=40, route_index=0)
    initialize_route_signals(planner, NS(get_traffic_lights_from_waypoint=discover))

    def agent_at(x, y=0., *, index=None, box_yaw=0., offset=(0., 0.)):
        if index is None:
            index = int(np.argmin(np.linalg.norm(points - [x, 0.], axis=1)))
        planner.route_index = index
        box = NS(location=NS(x=offset[0], y=offset[1]),
                 rotation=NS(yaw=box_yaw), extent=NS(x=2., y=1.))
        transform = NS(location=position(x, y), rotation=NS(yaw=angle))
        ego = NS(bounding_box=box, get_transform=lambda: transform)
        return NS(_vehicle=ego, _waypoint_planner=planner)

    return planner, lights, agent_at, rotation, origin, points


@pytest.mark.parametrize("angle,translation", [(0., (0., 0.)), (77., (80., -30.)), (180., (-12., 9.))])
def test_true_stop_distance_waits_for_body_and_official_rear_clearance(angle, translation):
    planner, lights, at, _, _, _ = _fixture(angle, translation)
    np.testing.assert_allclose([r.progress for r in planner._onsite_route_signals], [20., 40.])
    agent = at(5.)
    distance, selected = current_route_signal(agent)
    assert selected.light is lights[0]
    assert distance == pytest.approx(15.)
    assert planner.distances_to_next_traffic_lights[planner.route_index] == pytest.approx(15.)
    # Front entry, then a physically cleared rear, still cannot clear the
    # competition's rear segment, which extends one metre behind the body.
    agent = at(17.6, box_yaw=20., offset=(.3, .1))
    distance, selected = current_route_signal(agent)
    assert distance == pytest.approx(2.4) and selected.light is lights[0]
    distance, selected = current_route_signal(at(22.5))
    assert distance == pytest.approx(0.) and selected.light is lights[0]
    distance, selected = current_route_signal(at(23.1))
    assert selected.light is lights[1]
    assert distance == pytest.approx(16.9)
    assert planner.next_traffic_lights[planner.route_index] is lights[1]
    # Future signal remains live; cached geometry does not cache signal state.
    lights[1].state = "Green"
    assert current_route_signal(at(23.1))[1].light.state == "Green"


@pytest.mark.parametrize("angle", [0., 73., 180.])
def test_borrowed_corridor_keeps_original_signal_until_rear_probe_clears(angle):
    planner, lights, at, rotation, origin, _ = _fixture(angle)
    agent = at(21., 3.5)
    point = origin + rotation @ [20., 0.]
    agent._onsite_detour_signal = (
        SignalStopLine(lights[0], tuple(point), tuple(rotation[:, 0]), -1.75, 5.25), 200)
    distance, selected = current_route_signal(agent)
    assert selected.light is lights[0]  # rear and official probe remain before the line
    assert distance == pytest.approx(0.)
    agent = at(23.1, 3.5)
    agent._onsite_detour_signal = (
        SignalStopLine(lights[0], tuple(point), tuple(rotation[:, 0]), -1.75, 5.25), 200)
    distance, selected = current_route_signal(agent)
    assert distance == pytest.approx(16.9) and selected.light is lights[1]
    # Before entering, the same bound signal is retained.
    agent = at(15., 3.5)
    agent._onsite_detour_signal = (
        SignalStopLine(lights[0], tuple(point), tuple(rotation[:, 0]), -1.75, 5.25), 200)
    distance, selected = current_route_signal(agent)
    assert distance == pytest.approx(5.) and selected.light is lights[0]


def test_repeated_light_is_a_new_route_occurrence():
    planner, lights, at, _, _, points = _fixture(loop=True)
    records = planner._onsite_route_signals
    assert [r.line.light.id for r in records] == [10, 20, 10, 20]
    assert records[2].progress > records[1].progress
    # At the first visit after both lines, the next lap still has a future light
    # even though its world stop line is geometrically behind the current ego.
    distance, selected = current_route_signal(at(45.))
    assert selected.light is lights[0]
    assert distance > 50.
    # Approaching the second occurrence must not be skipped globally by actor ID.
    second = np.flatnonzero((np.abs(points[:, 0] - 15.) < 1e-6) & (np.abs(points[:, 1]) < 1e-6))[-1]
    distance, selected = current_route_signal(at(15., index=int(second)))
    assert selected.light is lights[0]
    assert distance == pytest.approx(5.)
    second = np.flatnonzero((np.abs(points[:, 0] - 21.) < 1e-6) & (np.abs(points[:, 1]) < 1e-6))[-1]
    assert current_route_signal(at(21., index=int(second)))[1].light is lights[0]
    second = np.flatnonzero((np.abs(points[:, 0] - 23.1) < 1e-6) & (np.abs(points[:, 1]) < 1e-6))[-1]
    assert current_route_signal(at(23.1, index=int(second)))[1].light is lights[1]


def test_signal_candidates_do_not_create_cross_road_or_reverse_crossings():
    planner, _, _, _, _, _ = _fixture()
    for waypoint in planner.route_waypoints:
        waypoint.road_id = 99
    light = NS(id=5, get_state=lambda: "Red", get_stop_waypoints=lambda: [NS(
        road_id=7, lane_id=1, lane_width=3.5, is_junction=True,
        transform=NS(location=NS(x=20., y=0.), rotation=NS(yaw=0.)))])
    initialize_route_signals(planner, NS(get_traffic_lights_from_waypoint=lambda *_: [light]))
    assert planner._onsite_route_signals == ()
    assert np.isinf(planner.distances_to_next_traffic_lights).all()
    for waypoint in planner.route_waypoints:
        waypoint.road_id = 7
    light.get_stop_waypoints = lambda: [NS(
        road_id=7, lane_id=1, lane_width=3.5, is_junction=True,
        transform=NS(location=NS(x=20., y=0.), rotation=NS(yaw=180.)))]
    initialize_route_signals(planner, NS(get_traffic_lights_from_waypoint=lambda *_: [light]))
    assert planner._onsite_route_signals == ()


def test_unrelated_world_light_is_never_resolved():
    planner, _, _, _, _, _ = _fixture()
    world = NS(get_traffic_lights_from_waypoint=lambda *_: [],
               get_actors=lambda: (_ for _ in ()).throw(AssertionError("scan of unrelated lights")))
    initialize_route_signals(planner, world)
    assert planner._onsite_route_signals == ()


@pytest.mark.parametrize("base", [[], [1., 2.], [[1., 2.]], [[0., 0.], [0., 0.]],
                                  [[0., 0.], [float("nan"), 1.]]])
def test_invalid_route_has_explicit_validation_error(base):
    planner = NS(original_route_points=base, route_waypoints=[None] * len(base))
    with pytest.raises(ValueError, match="signal route"):
        initialize_route_signals(planner, NS(get_traffic_lights_from_waypoint=lambda *_: []))


def test_route_endpoint_with_small_body_does_not_make_empty_projection():
    planner, _, at, _, _, points = _fixture()
    agent = at(points[-1, 0], index=len(points) - 1)
    agent._vehicle.bounding_box.extent = NS(x=.001, y=.001)
    distance, light = current_route_signal(agent)
    assert light is None and math.isinf(distance)


def test_route_geometry_is_final_before_any_signal_cache_is_built():
    from src.onsite_common.teacher.v4.control_backend.planning import initialize_route_info
    planner, lights, _, _, _, _ = _fixture()
    order = []
    world = NS(get_traffic_lights_from_waypoint=lambda *_: (
        [lights[0]] if order == ["geometry", "headings"] else
        (_ for _ in ()).throw(AssertionError("signals before final geometry"))))
    planner.route_points = planner.original_route_points.copy()

    def finalize():
        order.append("geometry")
        planner.original_route_points[:, 0] += 5.
        planner.route_points[:, 0] += 5.

    planner.prevent_too_early_lane_changes = finalize
    planner.compute_rotation_angles = lambda _: order.append("headings")
    planner.compute_distances_to_stop_signs = lambda *_: order.append("stops")
    planner.compute_speed_limits = lambda *_: order.append("speed")
    initialize_route_info(planner, world, None)
    assert order == ["geometry", "headings", "stops", "speed"]
    assert planner._onsite_route_signals[0].progress == pytest.approx(15.)


def test_detour_selects_later_occurrence_of_revisited_signal():
    from src.onsite_common.teacher.v4.control_backend.shadow import _detour_signal
    planner, _, _, _, _, _ = _fixture(loop=True)
    for record in planner._onsite_route_signals:
        borrowed = NS(lane_id=-1, lane_type=NS(name="Driving"), lane_width=3.5,
                      transform=NS(location=NS(x=record.line.point_xy[0], y=3.5),
                                   rotation=NS(yaw=180.)))
        record.waypoint.get_left_lane = lambda b=borrowed: b
    later = planner._onsite_route_signals[2]
    gate, index = _detour_signal(
        NS(_waypoint_planner=planner), later.index - 20, later.index + 20,
        NS(lane_id=1), NS(lane_id=-1), "left")
    assert index == later.index
    assert gate.light is later.line.light


@pytest.mark.parametrize("angle", [0., 73., 180.])
def test_body_offset_and_rotation_cannot_be_released_by_rear_probe_alone(angle):
    _, lights, at, _, _, _ = _fixture(angle)
    # The actor-origin rear probe is clear, but an offset/rotated physical box
    # remains behind. Both constraints are needed under rigid transformations.
    assert current_route_signal(at(23.1, offset=(-2., .2), box_yaw=30.))[1].light is lights[0]
    assert current_route_signal(at(25., offset=(-2., .2), box_yaw=30.))[1].light is lights[1]


def test_red_after_green_does_not_release_partially_entered_signal():
    planner, lights, at, _, _, _ = _fixture()
    lights[0].state = "Green"
    assert current_route_signal(at(17.9))[1].light is lights[0]
    lights[0].state = "Red"
    # The front overshoots while braking; remaining route distance is still
    # the true stop-line distance, clamped at zero after the origin passes.
    for x in [18.1, 19., 20., 22.5]:
        distance, light = current_route_signal(at(x))
        assert light.light is lights[0] and light.light.get_state() == "Red"
        assert distance == pytest.approx(max(0., 20. - x))
        assert planner.next_traffic_lights[planner.route_index] is lights[0]


@pytest.mark.parametrize("angle,translation", [(0., (0., 0.)), (71., (42., -19.))])
def test_actual_adapter_supplies_ordinary_signal_before_native_association(angle, translation):
    from src.onsite_common.teacher.v4.control_backend.shadow import TeacherV4ShadowAdapter
    from src.onsite_common.teacher.takeover import TakeoverStateMachine, _red_light_trigger
    planner, lights, at, _, _, _ = _fixture(angle, translation)
    agent = at(10.)
    ego = agent._vehicle
    ego.get_location = lambda: ego.get_transform().location
    ego.get_traffic_light = lambda: None
    waypoint = NS(lane_width=3.5, transform=NS(inverse_transform=lambda _: NS(y=0.)))
    ego.get_world = lambda: NS(get_map=lambda: NS(get_waypoint=lambda *a, **k: waypoint))
    adapter = object.__new__(TeacherV4ShadowAdapter)
    adapter._agent = agent
    signal = adapter.signal_stop_line()
    assert signal is planner._onsite_route_signals[0].line
    assert signal.light is lights[0]
    plan = [[0., float(x)] for x in range(2, 13, 2)]
    assert _red_light_trigger(plan, ego, max_curvature=.2) is None
    machine = TakeoverStateMachine()
    machine._max_curvature = .2
    decision = machine.step(
        timestamp=0., ego_actor=ego, student_plan=plan, actor_state=None,
        teacher_control=dict(throttle=0., brake=1.), bound_signal=signal)
    assert decision.control_authority == "teacher"
    assert decision.trigger.trigger_type == "red_light_violation"
    assert decision.trigger.details["stop_line_forward_m"] == pytest.approx(10.)
    lights[0].state = "Green"
    assert _red_light_trigger(plan, ego, bound_signal=adapter.signal_stop_line(),
                              max_curvature=.2) is None


def test_adapter_does_not_reuse_detour_corridor_on_later_visit():
    from src.onsite_common.teacher.v4.control_backend.shadow import TeacherV4ShadowAdapter
    planner, _, at, _, _, points = _fixture(loop=True)
    first, later = planner._onsite_route_signals[0], planner._onsite_route_signals[2]
    expanded = SignalStopLine(first.line.light, first.line.point_xy,
                              first.line.forward_xy, -2.1, 5.25)
    agent = at(15.)
    agent._onsite_detour_signal = (expanded, first.index)
    adapter = object.__new__(TeacherV4ShadowAdapter)
    adapter._agent = agent
    assert adapter.signal_stop_line() is expanded
    second = np.flatnonzero((abs(points[:, 0] - 15.) < 1e-6)
                           & (abs(points[:, 1]) < 1e-6))[-1]
    at(15., index=int(second))  # update the same planner's occurrence
    assert adapter.signal_stop_line() is later.line
    assert adapter.signal_stop_line().lateral_max == pytest.approx(2.1)
    # A new maneuver on this occurrence is selected immediately, not cached
    # from update_intent before route adaptation.
    agent._onsite_detour_signal = (expanded, later.index)
    assert adapter.signal_stop_line() is expanded


def test_ordinary_bound_keeps_official_finite_stop_line_width():
    from src.onsite_common.teacher.takeover import _red_light_trigger
    from src.onsite_common.teacher.v4.control_backend.shadow import TeacherV4ShadowAdapter
    planner, _, at, _, _, _ = _fixture()
    agent = at(10., 2.02)
    agent._vehicle.bounding_box.extent.y = .01
    adapter = object.__new__(TeacherV4ShadowAdapter)
    adapter._agent = agent
    signal = adapter.signal_stop_line()
    assert (signal.lateral_min, signal.lateral_max) == pytest.approx((-2.1, 2.1))
    plan = [[0., float(x)] for x in range(2, 13, 2)]
    assert _red_light_trigger(plan, agent._vehicle, bound_signal=signal,
                              max_curvature=.2) is not None
    narrower = SignalStopLine(signal.light, signal.point_xy, signal.forward_xy, -1.75, 1.75)
    assert _red_light_trigger(plan, agent._vehicle, bound_signal=narrower,
                              max_curvature=.2) is None


def test_execution_uses_ordinary_route_signal_before_native_association(monkeypatch):
    import sys
    from src.onsite_common.teacher.v4.control_backend.planning import execution_blocker
    planner, lights, at, _, _, _ = _fixture()
    agent = at(10.)
    ego = agent._vehicle
    ego.id, ego.type_id = 1, "vehicle.ego"
    ego.bounding_box.extent.z = .5
    ego.get_traffic_light = lambda: None
    agent._world = NS(get_actors=lambda: [ego])
    agent.world_map = NS(get_waypoint=lambda *a, **k: object())
    monkeypatch.setitem(sys.modules, "carla", NS(Location=lambda **k: NS(**k),
                                                LaneType=NS(Parking="Parking")))
    poses = np.zeros((31, 3))
    poses[:, 0] = np.linspace(0., 12., 31)
    assert execution_blocker(agent, poses) == "red_light"
    lights[0].state = "Green"
    assert execution_blocker(agent, poses) is None
