from pathlib import Path
import hashlib, json

ROOT = Path(__file__).resolve().parents[1]


def test_variant_snapshots_contain_sensor_tap_and_hashes_match():
    manifest = json.loads((ROOT / 'protocol/manifests/uniad_variants.json').read_text())
    for variant in ('original_fp32', 'optimized_tf32'):
        source = ROOT / 'protocol/manifests/variants' / variant / 'uniad_b2d_trajectory_agent.py'
        text = source.read_text()
        assert 'def _init_sensor_tap' in text
        assert "SENSOR_TAP_MODE" in text
        assert "sensor_frame_ids" in text
        assert manifest['variants'][variant]['sha256']['uniad_b2d_trajectory_agent.py'] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_read_frames_joins_zero_padded_episode_heavy_frames(tmp_path):
    import numpy as np
    from PIL import Image
    from src.onsite_uniad.collection.representation.sensor_input import CAMERAS, read_frames

    stream = tmp_path / 'sensor_stream_v1'
    episode = tmp_path / 'episode'
    frame_dir = episode / 'rgb' / '00000002'
    frame_dir.mkdir(parents=True)
    (episode / 'teacher').mkdir()
    cameras = {
        camera: {'frame_id': 42, 'path': 'rgb/{}/00000042.jpg'.format(camera)}
        for camera in CAMERAS
    }
    stream.mkdir()
    (stream / 'frames_v1.jsonl').write_text(
        json.dumps({'agent_step': 2, 'carla_frame_id': 42, 'cameras': cameras}) + '\n'
    )
    image = Image.fromarray(np.zeros((1, 1, 3), dtype=np.uint8), mode='RGB')
    for camera in CAMERAS:
        image.save(frame_dir / '{}.jpg'.format(camera))
    np.savez_compressed(
        episode / 'teacher' / '00000002.npz',
        trajectory=np.zeros((6, 2), dtype=np.float32),
    )

    samples = read_frames(stream, episode, 1)
    assert len(samples) == 1
    row, paths, teacher_path = samples[0]
    assert row['agent_step'] == 2
    assert all(path == frame_dir / '{}.jpg'.format(camera) for path, camera in zip(paths, CAMERAS))
    assert all(path.is_file() for path in paths)
    assert teacher_path == episode / 'teacher' / '00000002.npz'


def test_load_images_cache_reuses_raw_frames_without_changing_native_tensor(tmp_path):
    from collections import OrderedDict
    import numpy as np
    import torch
    from PIL import Image
    from src.onsite_uniad.collection.representation.sensor_input import load_images

    paths = []
    for index in range(2):
        path = tmp_path / '{}.jpg'.format(index)
        Image.fromarray(np.array([[[10 + index, 20, 30], [40, 50, 60]]], dtype=np.uint8), mode='RGB').save(path)
        paths.append(path)
    cache = OrderedDict()
    first = load_images(paths, torch.device('cpu'), image_cache=cache, image_cache_capacity=2)
    second = load_images(paths, torch.device('cpu'), image_cache=cache, image_cache_capacity=2)
    uncached = load_images(paths, torch.device('cpu'))
    assert torch.equal(first, second)
    assert torch.equal(first, uncached)
    assert first.shape == (1, 2, 3, 1, 2)
    assert len(cache) == 2


def test_load_images_cache_is_bounded(tmp_path):
    from collections import OrderedDict
    import numpy as np
    import torch
    from PIL import Image
    from src.onsite_uniad.collection.representation.sensor_input import load_images

    paths = []
    for index in range(3):
        path = tmp_path / '{}.jpg'.format(index)
        Image.fromarray(np.full((1, 1, 3), 20 + index, dtype=np.uint8), mode='RGB').save(path)
        paths.append(path)
    cache = OrderedDict()
    load_images(paths, torch.device('cpu'), image_cache=cache, image_cache_capacity=2)
    assert len(cache) == 2
    assert str(paths[0].resolve()) not in cache
