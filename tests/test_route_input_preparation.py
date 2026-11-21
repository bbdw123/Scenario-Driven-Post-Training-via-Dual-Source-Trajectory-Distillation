"""Topology correction must retain source identity and normal route semantics."""
from pathlib import Path
from types import SimpleNamespace
import xml.etree.ElementTree as ET

import pytest

from src.onsite_common.runtime.route_input import (
    RouteProjectionPolicy, prepare_route_config, project_dense_anchors)


POLICY = RouteProjectionPolicy(10.0, 1.0, 5.0, 20.0)


@pytest.mark.parametrize("field,value", [
    ("max_shift_m", float("nan")), ("max_shift_m", True),
    ("max_segment_ratio", 1), ("max_anchor_spacing_m", -1),
])
def test_invalid_geometry_limits_fail(field, value):
    values = dict(vars(POLICY), **{field: value})
    with pytest.raises(ValueError):
        RouteProjectionPolicy.from_config(values)


def native_map():
    carla = pytest.importorskip("carla")
    from agents.navigation.global_route_planner import GlobalRoutePlanner
    root = Path(__file__).resolve().parents[1]
    path = root / "data/raw/posttraining_v1/maps/abf177bcd9b66cfefb7ac4919f6456815f1384f4229f1343c8a6a90bbb7713c9.xodr"
    if not path.is_file():
        pytest.skip("native Town03 map unavailable")
    world_map = carla.Map("Town03", path.read_text())
    return carla, world_map, GlobalRoutePlanner(world_map, 1.0), root


def selected_route(tmp_path, root, route_id, carla):
    source = root / "third_party/official/competition/onsite-train-test-integration/leaderboard/data/partB.xml"
    node = ET.parse(source).find("route[@id='{}']".format(route_id))
    selected = ET.Element("routes")
    selected.append(node)
    path = tmp_path / "selected.xml"
    ET.ElementTree(selected).write(path, encoding="utf8", xml_declaration=True)
    points = [carla.Location(**{k: float(v) for k, v in point.attrib.items()})
              for point in node.find("waypoints")]
    return source, path, node, SimpleNamespace(keypoints=points)


@pytest.mark.parametrize("route_id,expected_changes", [("6601", 1), ("6605", 0)])
def test_native_dense_projection_preserves_route_contract(tmp_path, route_id, expected_changes):
    carla, world_map, planner, root = native_map()
    source, selected, original, config = selected_route(tmp_path, root, route_id, carla)
    source_bytes, selected_bytes = source.read_bytes(), selected.read_bytes()
    endpoints = [config.keypoints[0], config.keypoints[-1]]
    report = prepare_route_config(config, world_map, planner, selected, source, POLICY)
    assert source.read_bytes() == source_bytes
    assert len(report["changes"]) == expected_changes
    assert config.keypoints[0] is endpoints[0]
    assert config.keypoints[-1] is endpoints[1]
    effective = ET.parse(selected).find("route")
    for name in ("scenarios", "weathers"):
        assert ET.tostring(original.find(name)) == ET.tostring(effective.find(name))
    if expected_changes:
        assert report["original_dense_length_m"] > 500
        change = report["changes"][0]
        assert change["anchor_index"] == 7
        assert change["shift_m"] < 1
        assert max(change["effective_adjacent_lengths_m"]) < 15
        trace = []
        for a, b in zip(config.keypoints, config.keypoints[1:]):
            trace.extend(planner.trace_route(a, b))
        locations = [wp.transform.location for wp, _ in trace]
        length = sum(a.distance(b) for a, b in zip(locations, locations[1:]))
        assert 30 < length < 40
        assert report["effective_xml_sha256"] != report["selected_input_sha256"]
    else:
        assert selected.read_bytes() == selected_bytes
        assert report["effective_xml_sha256"] == report["selected_input_sha256"]


def test_unresolved_oversized_shift_is_not_silently_accepted(tmp_path):
    carla, world_map, planner, root = native_map()
    source, selected, _, config = selected_route(tmp_path, root, "6601", carla)
    before = selected.read_bytes()
    strict = RouteProjectionPolicy(10., .01, 5., 20.)
    with pytest.raises(ValueError, match="supported lanes"):
        prepare_route_config(config, world_map, planner, selected, source, strict)
    assert selected.read_bytes() == before


def test_source_xml_and_modified_input_rejected(tmp_path):
    carla, world_map, planner, root = native_map()
    source, selected, _, config = selected_route(tmp_path, root, "6601", carla)
    with pytest.raises(ValueError, match="separate owned XML"):
        prepare_route_config(config, world_map, planner, source, source, POLICY)
    selected.write_text(selected.read_text().replace('x="93.1"', 'x="93.9"'))
    with pytest.raises(ValueError, match="differs from the official"):
        prepare_route_config(config, world_map, planner, selected, source, POLICY)


def test_sparse_anchors_are_not_shortened(tmp_path):
    carla, world_map, planner, root = native_map()
    _, _, _, config = selected_route(tmp_path, root, "6601", carla)
    sparse = [config.keypoints[i] for i in (0, 7, 12)]
    effective, report = project_dense_anchors(sparse, world_map, planner, POLICY)
    assert effective == sparse
    assert report["changes"] == []


def test_installed_preparation_shares_input_with_original_interpolator(tmp_path, monkeypatch):
    import json
    import sys
    import types
    from src.onsite_common.runtime.route_input import install_route_preparation

    carla, world_map, planner, root = native_map()
    runtime = tmp_path / "experiments/stage1/b/batch/scene/run/runtime"
    runtime.mkdir(parents=True)
    (runtime.parent / "results").mkdir()
    source, selected, _, config = selected_route(runtime, root, "6601", carla)
    (runtime / "asset_metadata.json").write_text("{}")
    called = []

    class RouteScenario:
        def _get_route(self, route_config):
            from_xml = ET.parse(selected).findall("route/waypoints/position")
            for node, point in zip(from_xml, route_config.keypoints):
                assert abs(float(node.get("x")) - point.x) < 1e-4
            called.append(route_config)
            route = []
            for a, b in zip(route_config.keypoints, route_config.keypoints[1:]):
                route.extend((wp.transform, command) for wp, command in planner.trace_route(a, b))
            self.gps_route = [transform.location for transform, _ in route]
            return route

    scenario_module = types.ModuleType("leaderboard.scenarios.route_scenario")
    scenario_module.RouteScenario = RouteScenario
    provider_module = types.ModuleType("srunner.scenariomanager.carla_data_provider")
    provider_module.CarlaDataProvider = SimpleNamespace(get_map=lambda: world_map)
    monkeypatch.setitem(sys.modules, scenario_module.__name__, scenario_module)
    monkeypatch.setitem(sys.modules, provider_module.__name__, provider_module)
    install_route_preparation(tmp_path, runtime, selected, source, POLICY)
    scenario = RouteScenario()
    route = scenario._get_route(config)
    assert called == [config]
    assert len(scenario.gps_route) == len(route)
    report = json.loads((runtime.parent / "results/route_input_preparation.json").read_text())
    assert len(report["changes"]) == 1
    assert 30 < report["effective_dense_length_m"] < 40
    metadata = json.loads((runtime / "asset_metadata.json").read_text())
    assert metadata["route_input_preparation"]["effective_xml_sha256"] == report["effective_xml_sha256"]
