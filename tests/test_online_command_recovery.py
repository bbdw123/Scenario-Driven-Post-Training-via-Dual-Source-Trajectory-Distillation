"""Recorded online route state, rather than dense route commands, owns replay input."""
from src.onsite_uniad.collection.supervision.derive import verified_online_commands


def _ann(command, nodes):
    return {"command_near": command, "affects_ego_route_context": {
        "remaining_nodes": len(nodes), "official_window_xy": nodes}}


def test_command_recovery_requires_stable_or_one_step_route_state():
    first = [[0., 0.], [10., 0.], [30., 0.]]
    second = [[10., 0.], [30., 0.]]
    snapshots = {0: _ann(2, first), 2: _ann(2, first), 4: _ann(2, second)}
    positions = {i: [0., 0.] for i in range(6)}
    recovered = verified_online_commands(snapshots, positions, [0., 0.])
    assert [recovered[i]["command"] for i in range(6)] == [1] * 6
    assert recovered[1]["source"] == "stable_online_route_state"
    assert recovered[3]["source"] == "single_route_node_advance"
    assert recovered[5]["source"] == "terminal_no_pop_margin"


def test_uncertain_route_transition_does_not_invent_command():
    snapshots = {0: _ann(2, [[0., 0.], [10., 0.], [30., 0.]]),
                 2: _ann(4, [[30., 0.], [50., 0.]])}
    positions = {0: [0., 0.], 1: [1., 0.], 2: [2., 0.], 3: [48., 0.]}
    recovered = verified_online_commands(snapshots, positions, [0., 0.])
    assert set(recovered) == {0, 2}
