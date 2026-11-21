"""Official traffic-object boxes are level geometry, except no-trigger signs."""


from src.onsite_uniad.collection.supervision import derive


def _actor(identity, kind, x, trigger=True):
    actor = {
        "actor_id": identity, "type_id": kind, "location": [x, 0.0, 0.0],
        "rotation_pitch_roll_yaw": [0.0, 0.0, 0.0],
        "bbox": {"center_local": [0.0, 0.0, 1.0], "extent": [0.2, 0.2, 0.5]},
        "world_inverse": [[1.0, 0.0, 0.0, -x], [0.0, 1.0, 0.0, 0.0],
                          [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
        "velocity": [0.0, 0.0, 0.0], "attributes": {},
        "trigger_volume": {"location": [0.0, 0.0, 0.0]} if trigger else None,
    }
    return actor


def _level(category, x, width):
    return {"semantic_type": category, "bbox_world": {
        "center_local": [x, 1.0, 4.0], "extent": [width, 0.4, 1.3],
        "rotation_pitch_roll_yaw": [0.0, 0.0, 90.0]}}


def test_light_and_trigger_sign_use_unique_level_boxes(monkeypatch):
    monkeypatch.setattr(derive, "_actor_center", lambda actor: actor["location"])
    ego = _actor(1, "vehicle.lincoln.mkz_2020", 0.0)
    light = _actor(2, "traffic.traffic_light", 20.0)
    sign_a = _actor(3, "traffic.stop", 30.0)
    sign_b = _actor(4, "traffic.yield", 32.0)
    catalog = derive.LevelBoxCatalog([
        _level("TrafficLight", 20.5, 1.0),
        _level("TrafficSigns", 30.5, 0.5),
        _level("TrafficSigns", 32.5, 0.8),
    ])
    boxes = derive.official_candidate_boxes([ego, light, sign_a, sign_b], catalog, 1)
    by_id = {int(box["id"]): box for box in boxes}
    assert [box["id"] for box in boxes] == ["1", "2", "3", "4"]
    for identity, center, width in ((2, 20.5, 1.0), (3, 30.5, 0.5), (4, 32.5, 0.8)):
        assert by_id[identity]["center"] == [center, 1.0, 4.0]
        assert by_id[identity]["location"] == [center, 1.0, 4.0]
        assert by_id[identity]["rotation"] == [0.0, 0.0, 90.0]
        assert by_id[identity]["extent"] == [width, 0.4, 1.3]
    assert by_id[3]["world2sign"] == sign_a["world_inverse"]


def test_no_trigger_sign_uses_actor_box_and_unmatched_trigger_is_excluded(monkeypatch):
    monkeypatch.setattr(derive, "_actor_center", lambda actor: [actor["location"][0], 0.0, 1.0])
    ego = _actor(1, "vehicle.lincoln.mkz_2020", 0.0)
    warning = _actor(2, "static.prop.warningaccident", 12.0, trigger=False)
    warning["bbox"]["extent"] = [0.1, 0.2, 0.3]
    unmatched = _actor(3, "traffic.stop", 50.0)
    catalog = derive.LevelBoxCatalog([_level("TrafficSigns", 80.0, 1.0)])
    boxes = derive.official_candidate_boxes([ego, warning, unmatched], catalog, 1)
    assert [box["id"] for box in boxes] == ["1", "2"]
    assert boxes[1]["center"] == [12.0, 0.0, 1.0]
    assert boxes[1]["extent"] == [0.1, 0.2, 0.3]
    assert boxes[1]["world2sign"] == warning["world_inverse"]
