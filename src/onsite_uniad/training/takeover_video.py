"""Render a round-pool takeover explanation from recorded CARLA camera frames.

This presentation artifact is derived evidence, not a training target. Camera pixels
come only from the recorded six CARLA RGB streams; control numbers come from the
same-frame shadow observation written during collection.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import cv2
import numpy as np

CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_FRONT_RIGHT",
           "CAM_BACK", "CAM_BACK_LEFT", "CAM_BACK_RIGHT")
SIZE = (1920, 1080)
FPS = 20.0
NAME = "takeover_demo_v1"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_rows(path: Path) -> List[Dict[str, Any]]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows:
        raise ValueError("empty Teacher/Student control stream: " + str(path))
    frame_ids = [int(row["sensor_frame_ids"]["CAM_FRONT"]) for row in rows]
    if len(frame_ids) != len(set(frame_ids)) or frame_ids != sorted(frame_ids):
        raise ValueError("control rows have duplicate or out-of-order camera frames")
    for row in rows:
        frame = row["sensor_frame_ids"]["CAM_FRONT"]
        if any(row["sensor_frame_ids"].get(camera) != frame for camera in CAMERAS):
            raise ValueError("six camera frames disagree with control row")
        if row["control_authority"] not in ("student", "teacher"):
            raise ValueError("unknown control authority")
        for key in ("student_control", "applied_control"):
            if not all(np.isfinite(float(row[key][value])) for value in ("throttle", "brake", "steer")):
                raise ValueError("nonfinite recorded control")
    last_reason = None
    for row in rows:
        if row["control_authority"] == "teacher":
            trigger = (row.get("takeover") or {}).get("trigger_type")
            if trigger:
                last_reason = trigger
            row["_display_trigger_type"] = last_reason or "teacher_takeover"
        else:
            last_reason = None
    return rows



def _recorded_plans(path: Path, rows: Sequence[Dict[str, Any]]) -> Dict[int, np.ndarray]:
    """Join the executed Student plan to each shadow row by its CARLA frame."""
    metrics = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if len(metrics) != len(rows):
        raise ValueError("Student plan and Teacher control streams have different frame counts")
    plans: Dict[int, np.ndarray] = {}
    for metric, row in zip(metrics, rows):
        frame = int(row["world_frame"])
        if (int(metric["carla_world_frame"]) != frame
                or metric["agent_step"] != row["agent_step"]
                or any(metric["sensor_frame_ids"].get(camera) != row["sensor_frame_ids"].get(camera)
                       for camera in CAMERAS)):
            raise ValueError("Student plan and Teacher control streams disagree on frame identity")
        plan = np.asarray(metric["plan"], dtype=np.float64)
        if plan.shape != (6, 2) or not np.isfinite(plan).all():
            raise ValueError("invalid same-frame Student six-point plan")
        if frame in plans:
            raise ValueError("duplicate Student plan frame")
        # Native UniAD stores [right, forward]; Teacher stores [forward, right].
        plans[frame] = plan[:, ::-1].copy()
    return plans


def _front_camera(episode: Path) -> Dict[str, float]:
    camera = json.loads((episode / "calibration_v1.json").read_text())["cameras"]["CAM_FRONT"]
    values = {key: float(camera[key]) for key in
              ("x", "y", "z", "roll", "pitch", "yaw", "width", "height", "fov")}
    if (not all(np.isfinite(value) for value in values.values())
            or any(values[key] != 0 for key in ("roll", "pitch", "yaw"))
            or values["z"] <= 0 or values["width"] <= 0 or values["height"] <= 0
            or not 0 < values["fov"] < 180):
        raise ValueError("unsupported recorded front-camera calibration")
    return values


def _trajectory_segments(points: np.ndarray, camera: Dict[str, float],
                         image_size: Tuple[int, int]) -> List[Tuple[Tuple[int, int], Tuple[int, int]]]:
    width, height = image_size
    if (width, height) != (int(camera["width"]), int(camera["height"])):
        raise ValueError("front-camera JPEG size disagrees with recorded calibration")
    xy = np.asarray(points, dtype=np.float64)
    if xy.shape != (6, 2) or not np.isfinite(xy).all():
        raise ValueError("invalid six-point trajectory for front-camera projection")
    xy = np.vstack((np.zeros((1, 2), dtype=np.float64), xy))
    focal = width / (2.0 * np.tan(np.deg2rad(camera["fov"]) / 2.0))
    segments = []
    for start, end in zip(xy[:-1], xy[1:]):
        depth0, depth1 = start[0] - camera["x"], end[0] - camera["x"]
        if depth0 <= .05 and depth1 <= .05:
            continue
        if depth0 <= .05:
            start = start + ((.05 - depth0) / (depth1 - depth0)) * (end - start)
        elif depth1 <= .05:
            end = start + ((.05 - depth0) / (depth1 - depth0)) * (end - start)
        def pixel(point: np.ndarray) -> Tuple[int, int]:
            depth = max(.05, float(point[0] - camera["x"]))
            return (round(width / 2 + focal * (float(point[1]) - camera["y"]) / depth),
                    round(height / 2 + focal * camera["z"] / depth))
        visible, first, last = cv2.clipLine((0, 0, width, height), pixel(start), pixel(end))
        if visible:
            segments.append((first, last))
    return segments


def _front_with_trajectories(image: np.ndarray, row: Dict[str, Any],
                             student: np.ndarray, camera: Dict[str, float]) -> np.ndarray:
    if image is None:
        raise ValueError("recorded CARLA front-camera JPEG cannot be decoded")
    teacher = row["teacher"]
    if teacher["coordinate_frame"] != "carla_ego_x_forward_y_right":
        raise ValueError("Teacher trajectory coordinate frame is not CARLA ego")
    times = np.asarray(teacher["sample_times_seconds"], dtype=np.float64)
    if times.shape != (6,) or not np.allclose(times, np.arange(1, 7) * .5, atol=1e-6):
        raise ValueError("Teacher trajectory timebase is not six half-second points")
    teacher_xy = np.asarray(teacher["trajectory_xy"], dtype=np.float64)
    rendered = image.copy()
    size = (image.shape[1], image.shape[0])
    # Draw the wider Teacher stroke first so coincident paths retain both colours.
    for points, colour, thickness in ((teacher_xy, (79, 170, 250), 6),
                                      (student, (126, 221, 148), 3)):
        for first, last in _trajectory_segments(points, camera, size):
            cv2.line(rendered, first, last, colour, thickness, cv2.LINE_AA)
    return rendered


def _source_rows(episode: Path, experiment: Path, rows: Sequence[Dict[str, Any]]) -> Tuple[Path, List[Dict[str, Any]], str]:
    full = experiment / "results/sensor_stream_v1/rgb"
    selected = episode / "rgb_sensor_frames"
    def has_six(directory: Path, row: Dict[str, Any]) -> bool:
        frame = int(row["sensor_frame_ids"]["CAM_FRONT"])
        return all((directory / camera / ("%08d.jpg" % frame)).is_file() for camera in CAMERAS)
    if full.is_dir() and all(has_six(full, row) for row in rows):
        return full, list(rows), "complete experiment CARLA RGB"
    kept = [row for row in rows if has_six(selected, row)]
    expected = {int(path.stem) for path in (selected / "CAM_FRONT").glob("*.jpg")}
    observed = {int(row["sensor_frame_ids"]["CAM_FRONT"]) for row in kept}
    if not kept and not expected:
        raise FileNotFoundError("no recorded CARLA RGB camera frames are available")
    if observed != expected:
        raise ValueError("recorded six-camera frames do not join exactly to controls")
    if any(row["control_authority"] != "teacher" for row in kept):
        raise ValueError("raw selected camera stream includes unexpected Student authority")
    return selected, kept, "takeover-selected raw CARLA RGB"


def _sample_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    # Preserve both sides of authority changes, then sample the other 20 Hz rows at 10 Hz.
    chosen = {0, len(rows) - 1}
    chosen.update(range(0, len(rows), 2))
    for index in range(1, len(rows)):
        if rows[index]["control_authority"] != rows[index - 1]["control_authority"]:
            chosen.update((index - 1, index))
    return [rows[index] for index in sorted(chosen)]


def _text(canvas: np.ndarray, value: str, xy: Tuple[int, int], scale: float = 0.72,
          color: Tuple[int, int, int] = (242, 245, 248), thick: int = 2) -> None:
    cv2.putText(canvas, value, xy, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _panel(canvas: np.ndarray, image: np.ndarray, label: str,
           box: Tuple[int, int, int, int]) -> None:
    x, y, width, height = box
    if image is None:
        raise ValueError("recorded CARLA camera JPEG cannot be decoded: " + label)
    cv2.rectangle(canvas, (x - 2, y - 2), (x + width + 2, y + height + 2), (59, 68, 79), 2)
    original_height, original_width = image.shape[:2]
    ratio = min(width / original_width, height / original_height)
    scaled = cv2.resize(image, (round(original_width * ratio), round(original_height * ratio)),
                        interpolation=cv2.INTER_AREA)
    left = x + (width - scaled.shape[1]) // 2
    top = y + (height - scaled.shape[0]) // 2
    canvas[top:top + scaled.shape[0], left:left + scaled.shape[1]] = scaled
    if label != "CAM_FRONT":
        cv2.rectangle(canvas, (x + 10, y + 10), (x + 245, y + 46), (17, 24, 34), -1)
        _text(canvas, label.replace("CAM_", "").replace("_", " "), (x + 20, y + 37), 0.65)


def _control(canvas: np.ndarray, label: str, control: Dict[str, Any], y: int,
             accent: Tuple[int, int, int]) -> None:
    x = 550
    _text(canvas, label, (x, y), 0.64, accent)
    for index, (key, abbr) in enumerate((("throttle", "THR"), ("brake", "BRK"), ("steer", "STR"))):
        x0 = 860 + index * 335
        value = float(control[key])
        _text(canvas, "%s %+0.2f" % (abbr, value), (x0, y), 0.63)
        cv2.rectangle(canvas, (x0, y + 10), (x0 + 232, y + 21), (55, 65, 77), -1)
        extent = min(1.0, abs(value))
        cv2.rectangle(canvas, (x0, y + 10), (x0 + round(232 * extent), y + 21), accent, -1)


def _frame(row: Dict[str, Any], camera_root: Path, depth_root: Path, scene: str,
           source_label: str, index: int, total: int,
           student: np.ndarray, front_camera: Dict[str, float]) -> np.ndarray:
    canvas = np.full((SIZE[1], SIZE[0], 3), (13, 20, 29), dtype=np.uint8)
    authority = row["control_authority"]
    accent = (76, 174, 255) if authority == "teacher" else (120, 221, 132)
    cv2.rectangle(canvas, (0, 0), (SIZE[0], 86), (21, 31, 43), -1)
    cv2.rectangle(canvas, (0, 0), (14, 86), accent, -1)
    _text(canvas, "OnSite / B %s" % scene, (34, 57), 1.07)
    if "takeover-selected" in source_label:
        _text(canvas, "TAKEOVER CLIPS / TIME GAPS CUT", (420, 56), 0.63,
              (190, 204, 220))
    cv2.rectangle(canvas, (1320, 17), (1891, 73), accent, -1)
    _text(canvas, "TEACHER TAKEOVER" if authority == "teacher" else "STUDENT DRIVING",
          (1350, 56), 0.91, (13, 20, 29), 3)
    frame = int(row["sensor_frame_ids"]["CAM_FRONT"])
    positions = {
        "CAM_FRONT": (307, 109, 1305, 583),
        "CAM_FRONT_LEFT": (25, 109, 257, 280),
        "CAM_BACK_LEFT": (25, 407, 257, 280),
        "CAM_FRONT_RIGHT": (1637, 109, 257, 280),
        "CAM_BACK_RIGHT": (1637, 407, 257, 280),
        "CAM_BACK": (25, 716, 480, 270),
    }
    for camera in CAMERAS:
        image = cv2.imread(str(camera_root / camera / ("%08d.jpg" % frame)), cv2.IMREAD_COLOR)
        box = positions[camera]
        if camera == "CAM_BACK" and (depth_root / "CAM_FRONT" / ("%08d.png" % frame)).is_file():
            box = (25, 716, 230, 270)
        if camera == "CAM_FRONT":
            image = _front_with_trajectories(image, row, student, front_camera)
        _panel(canvas, image, camera, box)
    depth_path = depth_root / "CAM_FRONT" / ("%08d.png" % frame)
    if depth_path.is_file():
        encoded = cv2.imread(str(depth_path), cv2.IMREAD_COLOR)
        if encoded is None:
            raise ValueError("recorded CARLA depth PNG cannot be decoded")
        rgb24 = (encoded[:, :, 2].astype(np.float32)
                 + 256.0 * encoded[:, :, 1] + 65536.0 * encoded[:, :, 0])
        metres = rgb24 * (1000.0 / 16777215.0)
        visible = np.uint8(np.clip(255.0 * (1.0 - metres / 80.0), 0.0, 255.0))
        depth_image = cv2.applyColorMap(visible, cv2.COLORMAP_TURBO)
        _panel(canvas, depth_image, "DEPTH 0-80M", (265, 716, 240, 270))
    cv2.rectangle(canvas, (529, 716), (1894, 1002), (24, 35, 48), -1)
    cv2.rectangle(canvas, (529, 716), (537, 1002), accent, -1)
    takeover = row.get("takeover") or {}
    reason = str(row.get("_display_trigger_type") or takeover.get("trigger_type") or "monitoring")
    reason = reason.replace("_", " ").upper()
    second = float(row["carla_elapsed_second"])
    active_until = takeover.get("active_until")
    remaining = max(0.0, float(active_until) - second) if active_until is not None else 0.0
    status = "  |  %.1f s remaining" % remaining if authority == "teacher" else ""
    _text(canvas, "EVENT  " + reason[:40] + status, (550, 761), 0.77, accent)
    _text(canvas, "SIM %06.2f s   |   CARLA FRAME %d   |   CLIP %d / %d" % (second, frame, index + 1, total),
          (550, 805), 0.65)
    _control(canvas, "STUDENT", row["student_control"], 856, (126, 221, 148))
    teacher_control = row.get("teacher", {}).get("control")
    if teacher_control is None:
        raise ValueError("Teacher control missing from recorded row")
    _control(canvas, "TEACHER", teacher_control, 908, (79, 170, 250))
    _control(canvas, "EXECUTED", row["applied_control"], 960, (219, 210, 130))
    cv2.rectangle(canvas, (20, 1021), (1900, 1028), (49, 61, 72), -1)
    cv2.rectangle(canvas, (20, 1021), (20 + round(1880 * (index + 1) / total), 1028), accent, -1)
    _text(canvas, source_label + "  |  real CARLA cameras; no simulated views  |  Teacher-assisted source-model collection",
          (25, 1057), 0.52, (183, 194, 205), 1)
    return canvas


def _teacher_shadow_log(episode: Path, experiment: Path) -> Path:
    """Resolve the recorded Teacher stream from immutable run provenance.

    Shadow log filenames are namespaced by the active Teacher backend. The
    renderer must therefore use the episode/runtime provenance instead of a
    hard-coded backend name; otherwise a valid episode can be admitted while
    its presentation artifact is marked unavailable. A run without a
    Teacher version is accepted only when its runtime contains exactly one
    namespaced shadow stream, which preserves old single-backend episodes
    without guessing between multiple versions.
    """
    runtime = experiment / "runtime"
    metadata_candidates = [episode / "episode.json",
                           runtime / "raw_episode.json",
                           runtime / "teacher_seed_application.json",
                           runtime / "run_manifest.json"]
    versions = []
    for metadata_path in metadata_candidates:
        if not metadata_path.is_file():
            continue
        try:
            payload = json.loads(metadata_path.read_text())
        except (OSError, ValueError, TypeError):
            continue
        teacher = payload.get("teacher")
        values = (
            teacher.get("teacher_version") if isinstance(teacher, dict) else None,
            payload.get("teacher_version"),
            payload.get("teacher_generator"),
            payload.get("teacher_control_backend_version"),
        )
        for value in values:
            if isinstance(value, str) and value and value != "not_applicable":
                versions.append(value)
                break
    unique_versions = list(dict.fromkeys(versions))
    if unique_versions:
        if len(unique_versions) != 1:
            raise ValueError("Teacher provenance names multiple backends: "
                             + ", ".join(unique_versions))
        path = runtime / (unique_versions[0] + "_shadow_v1.jsonl")
        if not path.is_file():
            raise FileNotFoundError("recorded Teacher shadow stream is missing: "
                                    + str(path))
        return path
    streams = sorted(runtime.glob("teacher_*_shadow_v1.jsonl"))
    if not streams:
        raise FileNotFoundError("no namespaced Teacher shadow stream in " + str(runtime))
    if len(streams) != 1:
        raise ValueError("Teacher shadow stream is ambiguous: "
                         + ", ".join(path.name for path in streams))
    return streams[0]


def render_pool_episode(root: Path, episode: Path, experiment: Path,
                        *, replace_existing: bool = False) -> Dict[str, Any]:
    """Write an atomic MP4 and provenance JSON beside an admitted episode."""
    root = root.resolve(strict=True)
    episode = episode.resolve(strict=True)
    experiment = experiment.resolve(strict=True)
    episode.relative_to(root / "data/posttraining/b")
    experiment.relative_to(root / "experiments")
    if not (episode / "manifest.json").is_file():
        raise ValueError("missing admitted raw manifest")
    round_dir = episode.parent.parent
    if not round_dir.name.startswith("round-"):
        raise ValueError("pool episode has no round directory")
    round_index = int(round_dir.name[6:])
    source_checkpoint_sha256 = _sha256(round_dir / "source.pth")
    output = episode / (NAME + ".mp4")
    provenance = episode / (NAME + ".json")
    if not replace_existing and (output.exists() or provenance.exists()):
        raise FileExistsError("pool video already exists: " + str(output))
    try:
        log = _teacher_shadow_log(episode, experiment)
        rows = _read_rows(log)
        plans = _recorded_plans(experiment / "results/metric_info_v1.jsonl", rows)
        front_camera = _front_camera(episode)
        camera_root, available, source_label = _source_rows(episode, experiment, rows)
    except FileNotFoundError as error:
        if replace_existing:
            raise
        info = {"schema_version": "onsite_takeover_demo_v1", "status": "unavailable",
                "reason": str(error), "source_episode": str(episode.relative_to(root)),
                "source_experiment": str(experiment.relative_to(root)),
                "source_round_index": round_index,
                "source_checkpoint_sha256": source_checkpoint_sha256,
                "source_raw_manifest_sha256": _sha256(episode / "manifest.json")}
        staging_json = provenance.with_name("." + provenance.name + ".tmp")
        staging_json.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
        os.replace(staging_json, provenance)
        return info
    rendered = _sample_rows(available)
    temporary = episode / ("." + NAME + ".tmp.mp4")
    if temporary.exists():
        raise FileExistsError("unfinished pool video: " + str(temporary))
    scene = str(json.loads((episode / "episode.json").read_text())["identity"]["route_id"])
    depth_root = episode / "depth_sensor_frames"
    depth_available = any((depth_root / "CAM_FRONT").glob("*.png"))
    writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"mp4v"), FPS, SIZE)
    if not writer.isOpened():
        raise RuntimeError("OpenCV cannot open MP4 writer")
    try:
        try:
            for index, row in enumerate(rendered):
                writer.write(_frame(row, camera_root, depth_root, scene, source_label, index, len(rendered),
                                    plans[int(row["world_frame"])], front_camera))
        finally:
            writer.release()
        capture = cv2.VideoCapture(str(temporary))
        try:
            count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
            ok_first, first = capture.read()
            if count == 1:
                ok_last, last = ok_first, first
            else:
                capture.set(cv2.CAP_PROP_POS_FRAMES, count - 1)
                ok_last, last = capture.read()
            if (count != len(rendered) or not ok_first or not ok_last
                    or first is None or last is None):
                raise ValueError("rendered MP4 failed frame-count/decode verification")
        finally:
            capture.release()
        os.replace(temporary, output)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    info = {
        "schema_version": "onsite_takeover_demo_v1", "status": "complete", "source_episode": str(episode.relative_to(root)),
        "source_raw_manifest_sha256": _sha256(episode / "manifest.json"),
        "source_round_index": round_index,
        "source_checkpoint_sha256": source_checkpoint_sha256,
        "source_experiment": str(experiment.relative_to(root)),
        "source_control_stream": str(log.relative_to(root)),
        "source_student_plan_stream": str((experiment / "results/metric_info_v1.jsonl").relative_to(root)),
        "source_camera_calibration_sha256": _sha256(episode / "calibration_v1.json"),
        "source_camera_stream": str(camera_root.relative_to(root)),
        "camera_origin": "six recorded CARLA RGB sensors", "depth_available": depth_available,
        "selection": source_label, "rendered_frames": len(rendered),
        "source_frames": len(available), "video_fps": FPS,
        "render_policy": "every other 20 Hz row plus authority transitions; 20 fps playback; two projected front-camera trajectories",
        "video_codec": "mpeg4/mp4v", "video_bytes": output.stat().st_size,
        "video_sha256": _sha256(output), "video_path": str(output.relative_to(root)),
    }
    staging_json = provenance.with_name("." + provenance.name + ".tmp")
    staging_json.write_text(json.dumps(info, indent=2, sort_keys=True) + "\n")
    os.replace(staging_json, provenance)
    return info
