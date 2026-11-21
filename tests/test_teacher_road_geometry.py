"""Scoring geometry regressions; the native oracle fixture runs separately."""
import copy
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest

from src.onsite_common.teacher.v4 import TeacherV4Scorer
from src.onsite_common.teacher.v4.scorer import _project
from src.onsite_common.teacher.contracts import TeacherProposalBatch
from src.onsite_common.teacher.v4.road_geometry import CarlaRoadGeometry
from test_teacher_v4_proposals import _batch, _world, _actor_box


def _geometry(inside=True):
    client = SimpleNamespace(get_client_version=lambda: 'test-client')
    carla = SimpleNamespace(Client=lambda *a: client, Location=lambda **kw: SimpleNamespace(**kw),
                            LaneType=SimpleNamespace(Parking='parking'))
    road = SimpleNamespace(get_waypoint=lambda *a, **kw: object() if inside else None)
    return CarlaRoadGeometry(road, carla, xodr_sha256='a'*64, criterion_sha256='b'*64,
                             ego2world=np.eye(4), world_frame=1250, timestamp=12.5)


def test_navigation_chord_cannot_reject_native_driving_position():
    generated = _batch()
    # This test deliberately supplies an unrelated navigation route. Mark its
    # trajectory as a synthetic scoring case, since a real v4 generator must
    # stay bound to the exact route used to generate it.
    batch = TeacherProposalBatch(
        [replace(p, source="synthetic_navigation_chord_case")
         for p in generated.proposals], generated.timestamp, generated.source)
    state, context = _world(batch)
    # Deliberately unrelated navigation lookahead, not a road-boundary source.
    context['route']['centerline_xy'] = [[0., 0.], [100., 30.]]
    context['route']['legal_half_width_m'] = 1.0
    old = TeacherV4Scorer().score(batch, state, context)
    assert all(s.hard_rejection_reason == 'predicted_offroad' for s in old.scores)
    geometry = _geometry()
    context['road_geometry'] = geometry.binding
    new = TeacherV4Scorer(road_geometry=geometry).score(batch, state, context)
    assert new.scorer_version == '4'
    assert all(s.valid for s in new.scores)
    with pytest.raises(ValueError, match='road geometry'):
        TeacherV4Scorer().score(batch, state, context)


def test_native_road_does_not_disable_other_hard_constraints():
    batch = _batch()
    actor = _actor_box(batch, [[20., 0.]] * 31, half_length=1., half_width=.5)
    for actors, signal, stop_line, reason in [
        ([actor], 'none', None, 'predicted_actor_overlap'),
        ([], 'red', 10., 'predicted_red_light_crossing'),
    ]:
        state, context = _world(batch, actors, signal, stop_line)
        geometry = _geometry()
        context['road_geometry'] = geometry.binding
        scores = TeacherV4Scorer(road_geometry=geometry).score(batch, state, context)
        assert any(s.hard_rejection_reason == reason for s in scores.scores)
    state, context = _world(batch)
    geometry = _geometry(False)
    context['road_geometry'] = geometry.binding
    scores = TeacherV4Scorer(road_geometry=geometry).score(batch, state, context)
    assert all(s.hard_rejection_reason == 'predicted_offroad' for s in scores.scores)


def test_map_pose_and_frame_binding_fail_closed():
    geometry = _geometry()
    state, context = _world(_batch())
    context['road_geometry'] = geometry.binding
    geometry.validate_context(context)
    for key, value in [('xodr_sha256', 'c'*64), ('world_frame', 1251),
                       ('ego2world', np.diag([1., 1., -1., 1.]).tolist())]:
        changed = copy.deepcopy(context)
        changed['road_geometry'][key] = value
        with pytest.raises(ValueError, match='mismatch'):
            geometry.validate_context(changed)
    identity = geometry.binding
    identity['world_frame'] = 0
    assert geometry.binding['world_frame'] == 1250
    context['timestamp'] += 1
    with pytest.raises(ValueError, match='frame/time'):
        geometry.validate_context(context)


def test_saved_town_map_matches_unmodified_offroad_update():
    """Opt-in numerical fixture using real XODR, calibration and official code."""
    import ast
    import hashlib
    import json
    import os
    from pathlib import Path
    import pandas as pd
    root = os.environ.get('ONSITE_ROAD_PARITY_EPISODE')
    xodr = os.environ.get('ONSITE_ROAD_PARITY_XODR')
    source = os.environ.get('ONSITE_ROAD_PARITY_CRITERION')
    if not all((root, xodr, source)):
        pytest.skip('explicit raw episode, XODR and official source required')
    import carla
    from src.onsite_common.teacher.v4.road_geometry import load_saved_carla_map
    xodr_sha = hashlib.sha256(Path(xodr).read_bytes()).hexdigest()
    source_sha = hashlib.sha256(Path(source).read_bytes()).hexdigest()
    road, _ = load_saved_carla_map(Path(xodr), xodr_sha)
    tree = ast.parse(Path(source).read_text())
    cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == 'OffRoadTest')
    method = next(n for n in cls.body if isinstance(n, ast.FunctionDef) and n.name == 'update')
    # Compile the unchanged upstream update, substituting only simulator/time/log
    # providers. Road queries run against the actual CARLA map on both sides.
    env = dict(carla=carla, CarlaDataProvider=SimpleNamespace(get_location=lambda actor: actor),
               GameTime=SimpleNamespace(get_time=lambda: 0.),
               py_trees=SimpleNamespace(common=SimpleNamespace(Status=SimpleNamespace(RUNNING=1, FAILURE=2))))
    exec(compile(ast.Module(body=[method], type_ignores=[]), source, 'exec'), env)
    update = env['update']
    calibration = pd.read_parquet(Path(root)/'sensor_calibration_v2.parquet')
    outcomes = set()
    comparisons = 0
    for row in calibration.iloc[::10].to_dict('records'):
        payload = json.loads(row['payload_json'])
        matrix = np.array(payload['ego2world'])
        geometry = CarlaRoadGeometry(road, carla, xodr_sha256=xodr_sha, criterion_sha256=source_sha,
                                     ego2world=matrix, world_frame=int(row['frame_id']), timestamp=row['timestamp'])
        for x in (0., 1., 5., 10.):
            for y in (-10., -2., 0., 2., 10.):
                xyz = matrix @ [x, y, 0., 1.]
                oracle = SimpleNamespace(actor=carla.Location(x=float(xyz[0]), y=float(xyz[1]), z=float(xyz[2])),
                                         _map=road, _prev_time=None, _time_offroad=0., _duration=0.,
                                         _terminate_on_failure=False, test_status='INIT', status='INIT',
                                         logger=SimpleNamespace(debug=lambda *args: None))
                update(oracle)
                assert geometry.outside([[x, y]]) == oracle._offroad
                outcomes.add(oracle._offroad)
                comparisons += 1
    assert outcomes == {True, False}
    print('native_offroad_numerical_parity comparisons={} mismatch=0'.format(comparisons))


def test_route_projection_cannot_jump_to_revisited_branch():
    # The final branch comes back within 1 cm of the ego's reachable 7 m
    # position after more than 500 m of route arclength.
    route = [(0.0, 0.0), (10.0, 0.0), (10.0, 245.0),
             (7.0, 245.0), (7.0, 0.01)]
    point = (7.0, 0.02)
    unbounded, _ = _project(point, route)
    bounded, _ = _project(point, route, max_progress_m=7.01)
    assert unbounded > 500.0
    assert 6.99 < bounded <= 7.01
