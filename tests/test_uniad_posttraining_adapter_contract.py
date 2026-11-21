"""Coordinates, partial horizons, frozen scope and cache identity."""
from pathlib import Path

import numpy as np
import pytest
import torch

from src.onsite_common.posttraining.v1.trainer import masked_squared_error, continuous_preference_loss
from src.onsite_uniad.training.posttraining_adapter import (
    PREFIX, REGRESSION_KEYS, UniADPostTrainingAdapter)


def test_masked_loss_cannot_learn_unobserved_future():
    pred = torch.zeros(1, 6, 2, requires_grad=True)
    target = torch.ones(1, 6, 3)
    target[:, 2:] = 999
    mask = torch.tensor([[True, True, False, False, False, False]])
    loss = masked_squared_error(pred, target, mask).mean()
    assert float(loss) == 1
    loss.backward()
    assert pred.grad[:, :2].abs().sum() > 0
    assert pred.grad[:, 2:].abs().sum() == 0


def test_cached_trainer_anchor_is_frozen_source_behavior(tmp_path):
    from types import SimpleNamespace
    from src.onsite_common.posttraining.v1.contracts import TrainingData
    from src.onsite_common.posttraining.v1.trainer import CachedTrainer

    data = TrainingData(
        np.ones((2, 4), dtype=np.float32),
        np.zeros((2, 6, 2), dtype=np.float32),
        np.ones((2, 6), dtype=bool),
        np.ones(2, dtype=bool),
    )
    config = SimpleNamespace(
        imitation={"epochs": 1, "learning_rate": 1e-4},
        preference={"epochs": 1, "learning_rate": 1e-5, "beta": 1.0,
                    "margin": 0.5, "standard_deviation_m": 1.0},
        optimizer={"batch_size": 2, "weight_decay": 0.0, "betas": [0.9, 0.999],
                   "eps": 1e-8, "gradient_clip_norm": 1.0, "m0_anchor_weight": 0.5},
    )
    model = torch.nn.Linear(4, 12)
    trainer = CachedTrainer(model, data, config, tmp_path, "cpu")
    indices = torch.arange(2)
    with torch.no_grad():
        same = trainer._prediction(trainer.model, indices)
    assert float(trainer._anchor_loss(same, indices).max()) == 0.0
    with torch.no_grad():
        trainer.model.bias.add_(1.0)
        changed = trainer._prediction(trainer.model, indices)
    assert float(trainer._anchor_loss(changed, indices).mean()) > 0.0


def test_continuous_preference_uses_current_mode_and_matches_regression_derivative():
    pred = torch.zeros(2, 6, 2, requires_grad=True)
    target = torch.ones(2, 6, 3)
    mask = torch.ones(2, 6, dtype=torch.bool)
    result = continuous_preference_loss(pred, target, mask, beta=2, margin=.5, sigma=1)
    mse = masked_squared_error(pred, target, mask)
    expected = torch.nn.functional.softplus(.5 + mse) - torch.nn.functional.softplus(torch.tensor(.5))
    torch.testing.assert_allclose(result, expected)
    result.mean().backward()
    assert torch.isfinite(pred.grad).all() and (pred.grad < 0).all()


def test_checkpoint_export_changes_only_existing_branch_and_reloads(tmp_path):
    branch = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 12))
    state = {PREFIX + key: tensor.clone() for key, tensor in branch.state_dict().items()}
    state["img_backbone.frozen"] = torch.randn(4)
    checkpoint = tmp_path / "source.pth"
    torch.save({"state_dict": state}, checkpoint)
    native = tmp_path / "native.py"
    native.write_text("model=dict(planning_head=dict(embed_dims=256, planning_steps=6))")
    adapter = UniADPostTrainingAdapter(tmp_path, checkpoint, native)
    copied = adapter.build_model()
    with torch.no_grad():
        copied[2].bias.add_(.1)
    output = tmp_path / "trained.pth"
    audit = adapter.export(copied.state_dict(), output, {})
    assert set(audit["changed_tensors"]) <= REGRESSION_KEYS
    loaded = torch.load(output)["state_dict"]
    assert torch.equal(loaded["img_backbone.frozen"], state["img_backbone.frozen"])
    assert not torch.equal(loaded[PREFIX + "2.bias"], state[PREFIX + "2.bias"])


def test_cached_features_reject_changed_upstream_weights(tmp_path):
    branch = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(), torch.nn.Linear(256, 12))
    state = {PREFIX + key: tensor.clone() for key, tensor in branch.state_dict().items()}
    state["img_backbone.frozen"] = torch.zeros(1)
    source = tmp_path / "source.pth"
    torch.save({"state_dict": state}, source)
    native = tmp_path / "native.py"
    native.write_text("model={}")
    adapter = UniADPostTrainingAdapter(tmp_path, source, native)
    state["img_backbone.frozen"] = torch.ones(1)
    wrong = tmp_path / "wrong.pth"
    torch.save({"state_dict": state}, wrong)
    from src.onsite_common.posttraining.engine.checkpoints import sha256_file
    with pytest.raises(ValueError, match="frozen upstream"):
        adapter.verify_feature_checkpoint({"checkpoint_logical_name": str(wrong),
                                           "checkpoint_sha256": sha256_file(wrong)})


def test_prior_round_feature_source_is_relocated_by_pool_snapshot(tmp_path):
    import json
    from src.onsite_common.posttraining.engine.checkpoints import sha256_file

    branch = torch.nn.Sequential(torch.nn.Linear(256, 256), torch.nn.ReLU(),
                                 torch.nn.Linear(256, 12))
    state = {PREFIX + key: value.clone() for key, value in branch.state_dict().items()}
    state["img_backbone.frozen"] = torch.ones(4)
    pool_dir = tmp_path / "data/posttraining/b/round-01"
    pool_dir.mkdir(parents=True)
    old = pool_dir / "source.pth"
    torch.save({"state_dict": state}, old)
    new_state = {key: value.clone() for key, value in state.items()}
    new_state[PREFIX + "2.bias"] += 0.1
    current = tmp_path / "current.pth"
    torch.save({"state_dict": new_state}, current)
    native = tmp_path / "native.py"
    native.write_text("model={}")
    pool = pool_dir / "pool.json"
    pool.write_text(json.dumps({
        "source_checkpoint": str(old.relative_to(tmp_path)),
        "source_checkpoint_sha256": sha256_file(old)}))
    adapter = UniADPostTrainingAdapter(tmp_path, current, native)
    adapter.bind_feature_sources([{"path": str(pool.relative_to(tmp_path)),
                                   "sha256": sha256_file(pool)}])
    adapter.verify_feature_checkpoint({
        "checkpoint_logical_name": "/obsolete/server/absolute/path.pth",
        "checkpoint_sha256": sha256_file(old)})


def test_training_data_rejects_no_future_and_nonfinite_feature():
    from src.onsite_common.posttraining.v1.contracts import TrainingData
    x, y = np.ones((2, 256), dtype=np.float32), np.zeros((2, 6, 2), dtype=np.float32)
    mask = np.ones((2, 6), dtype=bool)
    mask[0] = False
    with pytest.raises(ValueError, match="command"):
        TrainingData(x, y, mask, np.ones(2, dtype=bool)).validate()
    mask[0] = True
    x[0, 0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        TrainingData(x, y, mask, np.ones(2, dtype=bool)).validate()


def test_dataset_bounds_redundant_stationary_command_runs(tmp_path):
    from types import SimpleNamespace
    from src.onsite_common.posttraining.v1.contracts import EpisodeSamples
    from src.onsite_common.posttraining.v1.data_preparation.manifest import prepare_dataset

    count = 100
    episode = tmp_path / "episode"
    episode.mkdir()
    targets = np.zeros((count, 6, 2), dtype=np.float32)
    targets[90:, 0, 1] = 0.2
    sample = EpisodeSamples(
        np.ones((count, 256), dtype=np.float32), targets,
        np.ones((count, 6), dtype=bool), np.arange(count), np.arange(count, dtype=float),
        ["clip"] * count, {"episode": str(episode), "episode_id": "episode",
                            "teacher_version": "teacher", "input_sha256": {}},
        np.zeros(count, dtype=np.float32))
    source = tmp_path / "source.pth"
    source.write_bytes(b"source")
    native = tmp_path / "native.py"
    native.write_text("# native fixture")
    from src.onsite_common.posttraining.engine.checkpoints import sha256_file
    adapter = SimpleNamespace(
        checkpoint=source, checkpoint_sha256=sha256_file(source), native_config=native,
        read_episode=lambda path, config: sample)
    output = tmp_path / "derived"
    manifest = prepare_dataset(adapter, [tmp_path / "episode"], [tmp_path / "episode"],
                               output, SimpleNamespace(data={"source": "b"},
                                                       strategy_version="test"), 1)
    assert manifest["sample_count"] == 50
    assert manifest["selection_policy"]["name"] == "bounded_stationary_interventions_v2"
    assert manifest["selection_policy"]["max_stationary_samples_per_run"] == 40


def test_dataset_selection_keeps_measured_motion_inside_stop_command_run():
    from src.onsite_common.posttraining.v1.contracts import EpisodeSamples
    from src.onsite_common.posttraining.v1.data_preparation.manifest import _selection_indices

    count = 100
    targets = np.zeros((count, 6, 2), dtype=np.float32)
    speeds = np.zeros(count, dtype=np.float32)
    speeds[40:50] = 1.0
    sample = EpisodeSamples(
        np.ones((count, 256), dtype=np.float32), targets,
        np.ones((count, 6), dtype=bool), np.arange(count), np.arange(count, dtype=float),
        ["clip"] * count, {}, speeds)
    selected = _selection_indices(sample)
    assert np.all(np.isin(np.arange(40, 50), selected))
    assert len(selected) == 90


def test_dataset_round_selection_and_tamper_rejection(tmp_path):
    from types import SimpleNamespace
    from src.onsite_common.posttraining.v1.contracts import EpisodeSamples
    from src.onsite_common.posttraining.v1.data_preparation.manifest import prepare_dataset, load_dataset
    from src.onsite_common.posttraining.engine.checkpoints import sha256_file
    episode = tmp_path / "data/raw/posttraining_v1/episode"
    episode.mkdir(parents=True)
    (episode / "manifest.json").write_text("{}")
    native = tmp_path / "native.py"
    native.write_text("# native fixture")
    source = tmp_path / "source.pth"
    source.write_bytes(b"source")
    masks = np.ones((2, 6), dtype=bool)
    masks[1] = False
    sample = EpisodeSamples(np.ones((2, 256), dtype=np.float32), np.zeros((2, 6, 2), dtype=np.float32),
                            masks, np.array([1, 2]), np.array([0, .05]), ["a", "a"], {
                                "episode": str(episode), "episode_id": "episode",
                                "teacher_version": "teacher", "input_sha256": {
                                    "manifest.json": sha256_file(episode / "manifest.json")}},
                            np.zeros(2, dtype=np.float32))
    adapter = SimpleNamespace(root=tmp_path, checkpoint=source, checkpoint_sha256=sha256_file(source),
                              native_config=native, read_episode=lambda path, config: sample)
    config = SimpleNamespace(data={"source": "b"}, strategy_version="test")
    output = tmp_path / "derived"
    manifest = prepare_dataset(adapter, [episode], [episode], output, config, 1)
    assert manifest["sample_count"] == 1
    data, _ = load_dataset(output / "manifest.json", adapter, config)
    assert len(data.features) == 1
    assert manifest["training_round_index"] == 1
    assert manifest["new_episode_ids"] == ["episode"]
    with (output / "samples.npz").open("ab") as stream:
        stream.write(b"tampered")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_dataset(output / "manifest.json", adapter, config)


def test_teacher_filter_keeps_borrowed_lane_and_rejects_explicit_failure():
    import pandas as pd
    from src.onsite_uniad.training.posttraining_adapter import failed_teacher_clips
    # The cumulative route-lane event does not identify physical offroad.
    events = pd.DataFrame({
        "event_type": ["TrafficEventType.OUTSIDE_ROUTE_LANES_INFRACTION",
                       "TrafficEventType.COLLISION_VEHICLE", "TrafficEventType.MIN_SPEED_INFRACTION"],
        "carla_elapsed_seconds": [4., 7., 4.]})
    times = np.arange(9, dtype=float)
    clips = ["a"] * 3 + ["b"] * 3 + ["c"] * 3
    assert failed_teacher_clips(events, times, clips) == {
        "c": ["TrafficEventType.COLLISION_VEHICLE"]}


@pytest.mark.parametrize("event", ["OUTSIDE_LANE_INFRACTION", "OFFROAD", "OFF_ROAD",
                                   "VEHICLE_BLOCKED", "ROUTE_TIMEOUT", "TRAFFIC_LIGHT_INFRACTION"])
def test_teacher_filter_keeps_explicit_failure_events(event):
    import pandas as pd
    from src.onsite_uniad.training.posttraining_adapter import failed_teacher_clips
    events = pd.DataFrame({"event_type": [event], "carla_elapsed_seconds": [1.]})
    assert failed_teacher_clips(events, np.arange(3.), ["a"] * 3) == {
        "a": [event]}


def test_empty_current_round_reports_failure_without_writing_dataset(tmp_path):
    from types import SimpleNamespace
    from src.onsite_common.posttraining.v1.contracts import EpisodeSamples
    from src.onsite_common.posttraining.v1.data_preparation.manifest import prepare_dataset
    episode = tmp_path / "episode"
    episode.mkdir()
    sample = EpisodeSamples(
        np.ones((2, 256), dtype=np.float32), np.zeros((2, 6, 2), dtype=np.float32),
        np.zeros((2, 6), dtype=bool), np.array([1, 2]), np.array([0, .05]), ["a", "a"],
        {"episode": str(episode), "episode_id": "episode", "teacher_version": "teacher",
         "rejected_teacher_clips": {"a": ["COLLISION_VEHICLE"]}},
        np.zeros(2, dtype=np.float32))
    adapter = SimpleNamespace(read_episode=lambda path, config: sample)
    output = tmp_path / "derived"
    with pytest.raises(ValueError, match="COLLISION_VEHICLE"):
        prepare_dataset(adapter, [episode], [episode], output, SimpleNamespace(data={}), 1)
    assert not output.exists()


def test_red_failure_filter_preserves_prediction_triggers_and_student_events():
    import pandas as pd
    from src.onsite_uniad.training.posttraining_adapter import failed_teacher_clips
    events = pd.DataFrame({
        "event_type": ["red_light_violation", "teacher_takeover",
                       "TrafficEventType.TRAFFIC_LIGHT_INFRACTION",
                       "TrafficEventType.TRAFFIC_LIGHT_INFRACTION"],
        "carla_elapsed_seconds": [.5, 1., 3., 5.]})
    times = np.array([0., 1., 2., 4., 5., 6.])
    # The event at 3 s occurs outside both Teacher windows, while 5 s is
    # an actual Teacher failure. A predicted red entry is a useful target.
    assert failed_teacher_clips(events, times, ["a"] * 3 + ["b"] * 3) == {
        "b": ["TrafficEventType.TRAFFIC_LIGHT_INFRACTION"]}


def test_recovery_gate_distinguishes_transient_wait_from_repeated_futile_control():
    import pandas as pd
    from src.onsite_uniad.training.posttraining_adapter import verify_teacher_recovery

    def records(displacements, *, braking=False):
        state, throttle, brake, clips = [], [], [], []
        origin = 0.0
        for clip, distance in enumerate(displacements):
            for i in range(40):
                state.append({"location": [origin + distance * i / 39, 0.0, 0.0]})
                throttle.append(0.0 if braking else 0.75)
                brake.append(1.0 if braking else 0.0)
                clips.append(str(clip))
            origin += distance
        return (pd.DataFrame({"state": state}),
                pd.DataFrame({"teacher_throttle": throttle, "teacher_brake": brake}),
                clips)

    timeline, teacher, clips = records([0.1, 0.2, 0.1, 2.0, 0.1])
    verify_teacher_recovery(timeline, teacher, clips, 0.05)
    timeline, teacher, clips = records([0.1, 0.2, 0.1, 0.2])
    with pytest.raises(ValueError, match="repeatedly requested propulsion"):
        verify_teacher_recovery(timeline, teacher, clips, 0.05)
    timeline, teacher, clips = records([0.0] * 5, braking=True)
    verify_teacher_recovery(timeline, teacher, clips, 0.05)


def test_preference_uses_only_current_round_samples(tmp_path):
    from types import SimpleNamespace
    from src.onsite_common.posttraining.v1.contracts import TrainingData
    from src.onsite_common.posttraining.v1.trainer import CachedTrainer

    data = TrainingData(
        np.eye(2, 4, dtype=np.float32),
        np.ones((2, 6, 2), dtype=np.float32),
        np.ones((2, 6), dtype=bool),
        np.array([False, True]),
    )
    config = SimpleNamespace(
        preference={"epochs": 2, "learning_rate": .01, "beta": 1.0,
                    "margin": .5, "standard_deviation_m": 1.0},
        optimizer={"batch_size": 1, "weight_decay": 0.0, "betas": [.9, .999],
                   "eps": 1e-8, "gradient_clip_norm": 1.0, "m0_anchor_weight": 0.0},
    )
    model = torch.nn.Linear(4, 12)
    with torch.no_grad():
        model.weight.zero_()
        model.bias.zero_()
    trainer = CachedTrainer(model, data, config, tmp_path, "cpu")
    _, metrics = trainer.fit_phase("preference")
    assert metrics["samples"] == 1
    assert metrics["optimizer_steps"] == 2
    assert torch.count_nonzero(model.weight[:, 0]) == 0
    assert torch.count_nonzero(model.weight[:, 1]) > 0
    assert metrics["best"]["mse_xy"] < metrics["initial"]["mse_xy"]


def test_cumulative_manifest_records_new_episode_without_per_frame_round_label(tmp_path):
    from types import SimpleNamespace
    from src.onsite_common.posttraining.v1.contracts import EpisodeSamples
    from src.onsite_common.posttraining.v1.data_preparation.manifest import prepare_dataset, load_dataset
    from src.onsite_common.posttraining.engine.checkpoints import sha256_file
    import pandas as pd

    raw_root = tmp_path / "data/raw/posttraining_v1"
    episodes = [raw_root / name for name in ("prior", "new")]
    for episode in episodes:
        episode.mkdir(parents=True)
        (episode / "manifest.json").write_text("{}")
    source = tmp_path / "source.pth"
    source.write_bytes(b"source")
    native = tmp_path / "native.py"
    native.write_text("# native fixture")

    def read_episode(path, _config):
        return EpisodeSamples(
            np.ones((1, 256), dtype=np.float32),
            np.ones((1, 6, 2), dtype=np.float32),
            np.ones((1, 6), dtype=bool),
            np.array([1]), np.array([0.0]), ["clip"],
            {"episode": str(path), "episode_id": path.name,
             "teacher_version": "teacher",
             "input_sha256": {"manifest.json": sha256_file(path / "manifest.json")}},
            np.ones(1, dtype=np.float32))

    adapter = SimpleNamespace(
        root=tmp_path, checkpoint=source, checkpoint_sha256=sha256_file(source),
        native_config=native, read_episode=read_episode)
    config = SimpleNamespace(data={"source": "b"}, strategy_version="test")
    pool = tmp_path / "data/posttraining/b/round-02/pool.json"
    pool.parent.mkdir(parents=True)
    pool.write_text("{\"round_index\":2}")
    snapshot = {"path": str(pool.relative_to(tmp_path)), "sha256": sha256_file(pool)}
    output = tmp_path / "derived"
    manifest = prepare_dataset(adapter, episodes, episodes[1:], output, config, 2, [snapshot])
    pool.write_text("{\"round_index\":2,\"later_append\":true}")
    data, reloaded = load_dataset(output / "manifest.json", adapter, config)
    assert manifest["pool_snapshots"][0]["sha256"] == snapshot["sha256"]
    assert manifest["training_round_index"] == reloaded["training_round_index"] == 2
    assert manifest["new_episode_ids"] == ["new"]
    assert [source["episode_id"] for source in manifest["sources"]] == ["prior", "new"]
    assert manifest["sample_count"] == len(data.features) == 2
    with np.load(output / "samples.npz", allow_pickle=False) as arrays:
        assert set(arrays.files) == {"features", "targets", "masks", "current_mask"}
        assert arrays["current_mask"].tolist() == [False, True]
    assert "current_round" not in pd.read_parquet(output / "samples.parquet").columns
