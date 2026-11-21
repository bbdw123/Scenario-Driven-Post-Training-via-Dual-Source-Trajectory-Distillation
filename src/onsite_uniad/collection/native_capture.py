"""Bounded, versioned native capture for UniAD closed-loop collection.

The default ``compact`` capture keeps the existing lightweight uncertainty and
attention summaries. Optional profiles add explicit diagnostics and exact
PlanningHeadSingleMode replay inputs. Only numeric arrays are written: no
model object, Python pickle, or implicit precision fallback crosses this
boundary.
"""
from __future__ import annotations

import atexit
import hashlib
import json
import os
import queue
import threading
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

CAPTURE_PROFILES = frozenset(("compact", "diagnostic", "planner_replay", "diagnostic_planner", "motion_planner_replay"))
DIAGNOSTIC_PROFILES = frozenset(("diagnostic", "diagnostic_planner"))
PLANNER_PROFILES = frozenset(("planner_replay", "diagnostic_planner", "motion_planner_replay"))
MOTION_PROFILES = frozenset(("motion_planner_replay",))
PERCEPTION_KEYS = (
    "boxes_3d", "scores_3d", "labels_3d", "track_scores", "track_ids",
    "boxes_3d_det", "scores_3d_det", "labels_3d_det",
    "sdc_boxes_3d", "sdc_scores_3d", "sdc_track_scores",
    "occ_seg_out", "occ_ins_seg_out",
)
PLANNER_ARG_NAMES = (
    "planner_bev_embed", "planner_occ_mask", "planner_bev_pos",
    "planner_sdc_traj_query", "planner_sdc_track_query", "planner_command",
)
MOTION_ARG_NAMES = (
    "motion_bev_embed", "motion_track_query", "motion_lane_query",
    "motion_lane_query_pos", "motion_track_bbox_results",
)


def validate_capture_profile(value: str) -> str:
    value = str(value)
    if value not in CAPTURE_PROFILES:
        raise ValueError("unknown UniAD capture profile: {}".format(value))
    return value


def needs_diagnostics(profile: str) -> bool:
    return validate_capture_profile(profile) in DIAGNOSTIC_PROFILES


def needs_planner_replay(profile: str) -> bool:
    return validate_capture_profile(profile) in PLANNER_PROFILES


def needs_motion_replay(profile: str) -> bool:
    return validate_capture_profile(profile) in MOTION_PROFILES


def _to_numpy(value: Any, name: str) -> np.ndarray:
    """Convert native tensors, including decoder sequences, without dtype changes."""
    if value is None:
        raise ValueError("native capture {} is None".format(name))
    if hasattr(value, "tensor") and not isinstance(value, (np.ndarray, list, tuple)):
        value = value.tensor
    if hasattr(value, "detach"):
        array = value.detach().to(device="cpu").numpy()
    elif isinstance(value, (list, tuple)):
        converted = [_to_numpy(item, "{}[{}]".format(name, index))
                     for index, item in enumerate(value)]
        try:
            array = np.stack(converted, axis=0)
        except ValueError as exc:
            raise ValueError("native capture {} has inconsistent sequence shapes".format(name)) from exc
    else:
        array = np.asarray(value)
    if array.dtype == object:
        raise ValueError("native capture {} has forbidden object dtype".format(name))
    if array.dtype.kind not in "biuf":
        raise ValueError("native capture {} must be numeric".format(name))
    if array.dtype.kind == "f" and not np.isfinite(array).all():
        raise ValueError("native capture {} contains nonfinite values".format(name))
    return array


def _find(mapping: Mapping[str, Any], key: str) -> Any:
    value = mapping.get(key)
    if value is not None:
        return value
    for nested_name in ("occ", "track", "pts_bbox"):
        nested = mapping.get(nested_name)
        if isinstance(nested, Mapping):
            native_key = key[4:] if nested_name == "occ" and key.startswith("occ_") else key
            value = nested.get(native_key)
            if value is not None:
                return value
    return None


def build_perception_diagnostics(result: Mapping[str, Any]) -> Dict[str, np.ndarray]:
    """Extract fixed detection/tracking/occupancy diagnosis arrays."""
    arrays: Dict[str, np.ndarray] = {}
    for key in PERCEPTION_KEYS:
        value = _find(result, key)
        if value is None:
            continue
        arrays["perception_" + key] = _to_numpy(value, "perception_" + key)
    if not arrays:
        raise RuntimeError("UniAD inference returned no perception diagnosis fields")
    arrays["perception_payload_present"] = np.asarray(1, dtype=np.uint8)
    return arrays


def _planner_values_from_args(args: Sequence[Any]) -> Dict[str, Any]:
    if len(args) != 6:
        raise RuntimeError(
            "PlanningHeadSingleMode.forward signature changed: expected 6 positional arguments, got {}".format(
                len(args)))
    return dict(zip(PLANNER_ARG_NAMES, args))


def _motion_values_from_args(args: Sequence[Any]) -> Dict[str, Any]:
    if len(args) != 5:
        raise RuntimeError(
            "MotionHead.forward signature changed: expected 5 positional arguments, got {}".format(
                len(args)))
    return dict(zip(MOTION_ARG_NAMES, args))


def build_planner_replay(
    bev_embed: Any,
    bev_pos: Any,
    sdc_traj_query: Any,
    sdc_track_query: Any,
    command: Any,
    occ_mask: Any = None,
    include_bev_pos: bool = True,
) -> Dict[str, np.ndarray]:
    """Build exact PlanningHeadSingleMode.forward tensors, preserving dtypes."""
    values = {
        "planner_bev_embed": bev_embed,
        "planner_bev_pos": bev_pos,
        "planner_sdc_traj_query": sdc_traj_query,
        "planner_sdc_track_query": sdc_track_query,
        "planner_command": command,
    }
    arrays = {key: _to_numpy(value, key) for key, value in values.items()
              if key != "planner_bev_pos" or include_bev_pos}
    bev_pos_shape = tuple(bev_pos.shape) if hasattr(bev_pos, "shape") else np.asarray(bev_pos).shape
    arrays["planner_command"] = arrays["planner_command"].astype(np.int64, copy=False)
    if occ_mask is None:
        arrays["planner_occ_mask_present"] = np.asarray(0, dtype=np.uint8)
    else:
        arrays["planner_occ_mask"] = _to_numpy(occ_mask, "planner_occ_mask")
        arrays["planner_occ_mask_present"] = np.asarray(1, dtype=np.uint8)
    if arrays["planner_bev_embed"].ndim != 3:
        raise ValueError("planner_bev_embed must be [H*W,B,C]")
    if len(bev_pos_shape) != 4:
        raise ValueError("planner_bev_pos must be [B,C,H,W]")
    if arrays["planner_bev_embed"].shape[0] != (
            bev_pos_shape[2] * bev_pos_shape[3]):
        raise ValueError("planner BEV feature and positional shapes disagree")
    if arrays["planner_sdc_traj_query"].ndim != 4:
        raise ValueError("planner_sdc_traj_query must be [decoder,B,modes,C]")
    if arrays["planner_sdc_track_query"].ndim != 2:
        raise ValueError("planner_sdc_track_query must be [B,C]")
    if arrays["planner_command"].size != 1:
        raise ValueError("planner_command must contain one command")
    return arrays


def build_motion_replay(
    track_query: Any,
    lane_query: Any,
    lane_query_pos: Any,
    track_bbox_results: Any,
) -> Dict[str, np.ndarray]:
    """Serialize the complete native MotionHead.forward boundary.

    The BEV tensor is intentionally not duplicated: the writer verifies that
    ``motion_bev_embed`` is identical to the planner BEV and stores it once.
    Tracking boxes are split into numeric arrays so framework box objects do
    not cross the cache boundary.
    """
    arrays = {
        "motion_track_query": _to_numpy(track_query, "motion_track_query"),
        "motion_lane_query": _to_numpy(lane_query, "motion_lane_query"),
        "motion_lane_query_pos": _to_numpy(lane_query_pos, "motion_lane_query_pos"),
    }
    if arrays["motion_track_query"].ndim != 4:
        raise ValueError("motion_track_query must be [B,decoder,agents,C]")
    if arrays["motion_lane_query"].ndim < 2 or arrays["motion_lane_query_pos"].ndim < 2:
        raise ValueError("motion lane query tensors must retain batch and feature dimensions")
    if not isinstance(track_bbox_results, (list, tuple)):
        raise ValueError("motion track_bbox_results must be a list or tuple")
    if len(track_bbox_results) == 1:
        entry = track_bbox_results[0]
    elif len(track_bbox_results) == 5:
        entry = track_bbox_results
    else:
        raise ValueError("motion track_bbox_results must contain one batch entry")
    if not isinstance(entry, (list, tuple)) or len(entry) != 5:
        raise ValueError("motion track_bbox_results entry must be (boxes,scores,labels,bbox_index,mask)")
    boxes, scores, labels, bbox_index, mask = entry
    arrays.update({
        "motion_track_boxes": _to_numpy(boxes, "motion_track_boxes"),
        "motion_track_scores": _to_numpy(scores, "motion_track_scores"),
        "motion_track_labels": _to_numpy(labels, "motion_track_labels"),
        "motion_track_bbox_index": _to_numpy(bbox_index, "motion_track_bbox_index"),
        "motion_track_mask": _to_numpy(mask, "motion_track_mask"),
    })
    arrays["motion_payload_present"] = np.asarray(1, dtype=np.uint8)
    return arrays


def build_payload(
    result: Mapping[str, Any], *, profile: str,
    bev_embed: Any = None, bev_pos: Any = None,
    sdc_traj_query: Any = None, sdc_track_query: Any = None,
    command: Any = None, occ_mask: Any = None,
    planner_args: Optional[Sequence[Any]] = None,
    motion_args: Optional[Sequence[Any]] = None,
) -> Dict[str, np.ndarray]:
    profile = validate_capture_profile(profile)
    arrays: Dict[str, np.ndarray] = {}
    if needs_diagnostics(profile):
        arrays.update(build_perception_diagnostics(result))
    if needs_planner_replay(profile):
        if planner_args is not None:
            values = _planner_values_from_args(planner_args)
            bev_embed = values["planner_bev_embed"]
            occ_mask = values["planner_occ_mask"]
            bev_pos = values["planner_bev_pos"]
            sdc_traj_query = values["planner_sdc_traj_query"]
            sdc_track_query = values["planner_sdc_track_query"]
            command = values["planner_command"]
        if any(value is None for value in (bev_embed, bev_pos, sdc_traj_query,
                                           sdc_track_query, command)):
            raise RuntimeError("planner replay profile missing a required native tensor")
        arrays.update(build_planner_replay(
            bev_embed, bev_pos, sdc_traj_query, sdc_track_query, command,
            occ_mask=occ_mask,
        ))
    if needs_motion_replay(profile):
        if motion_args is None:
            raise RuntimeError("motion planner replay profile missing MotionHead.forward args")
        motion_values = _motion_values_from_args(motion_args)
        arrays.update(build_motion_replay(
            motion_values["motion_track_query"], motion_values["motion_lane_query"],
            motion_values["motion_lane_query_pos"], motion_values["motion_track_bbox_results"],
        ))
    if not arrays:
        raise ValueError("capture profile produced no native payload")
    return arrays


def _array_digest(array: np.ndarray) -> str:
    descriptor = "{}:{}:".format(array.dtype.str, tuple(array.shape)).encode("utf-8")
    return hashlib.sha256(descriptor + np.ascontiguousarray(array).tobytes()).hexdigest()


def _same_native_tensor(left: Any, right: Any) -> bool:
    if hasattr(left, "detach") and hasattr(right, "detach"):
        import torch
        return (left.dtype == right.dtype and tuple(left.shape) == tuple(right.shape)
                and torch.equal(left, right))
    return np.array_equal(np.asarray(left), np.asarray(right))


def write_payload(path: Path, payload: Mapping[str, Any], *, max_bytes: int = 512 * 1024 * 1024) -> None:
    path = Path(path)
    if path.exists() or path.is_symlink():
        raise FileExistsError(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    converted = {str(key): _to_numpy(value, str(key)) for key, value in payload.items()}
    total_bytes = sum(int(value.nbytes) for value in converted.values())
    if total_bytes > int(max_bytes):
        raise ValueError("native capture payload exceeds {} bytes: {}".format(max_bytes, total_bytes))
    # Planner BEV features are high-entropy float tensors: ZIP compression
    # saves only a few percent while making the capture writer CPU-bound.
    # Store standard NPZ members directly; load_payload() remains compatible
    # with existing compressed caches.
    np.savez(path, **converted)


def load_payload(path: Path) -> Dict[str, np.ndarray]:
    path = Path(path)
    if path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as source:
        payload = {str(key): np.asarray(source[key]) for key in source.files}
    if not payload:
        raise ValueError("native capture file is empty: {}".format(path))
    for key, value in payload.items():
        _to_numpy(value, key)
    return payload


class NativeCaptureWriter:
    """Per-episode writer for optional native caches.

    The root is ``results/record/native_cache_v1``. Each frame is a standalone
    NPZ; immutable BEV positional tensors are content-addressed under assets/.
    Native payload conversion and serialization run in a bounded background queue
    so the CARLA callback can overlap disk/CPU work with the next model forward.
    The queue is deliberately small because queued jobs retain CUDA tensors.
    """

    def __init__(self, root: Path, profile: str,
                 *, reference_prefix: str = "record/native_cache_v1",
                 max_bytes: Optional[int] = None,
                 async_write: Optional[bool] = None,
                 queue_size: Optional[int] = None) -> None:
        self.profile = validate_capture_profile(profile)
        if self.profile == "compact":
            raise ValueError("NativeCaptureWriter is only for non-compact profiles")
        self.root = Path(root)
        if self.root.exists() or self.root.is_symlink():
            raise FileExistsError("native cache root already exists: {}".format(self.root))
        self.root.mkdir(parents=True, exist_ok=False)
        self.asset_root = self.root / "assets"
        self.asset_root.mkdir()
        self.reference_prefix = str(reference_prefix).strip("/")
        if not self.reference_prefix:
            raise ValueError("native cache reference prefix is empty")
        if max_bytes is None:
            max_bytes = int(os.environ.get("ONSITE_NATIVE_CAPTURE_MAX_BYTES", str(512 * 1024 * 1024)))
        if max_bytes <= 0:
            raise ValueError("native capture max bytes must be positive")
        self.max_bytes = int(max_bytes)
        if async_write is None:
            async_write = os.environ.get("ONSITE_NATIVE_CAPTURE_ASYNC", "1") not in {"0", "false", "False"}
        self.async_write = bool(async_write)
        if queue_size is None:
            queue_size = int(os.environ.get("ONSITE_NATIVE_CAPTURE_QUEUE_SIZE", "2"))
        if int(queue_size) <= 0 or int(queue_size) > 32:
            raise ValueError("native capture queue size must be in [1, 32]")
        self.queue_size = int(queue_size)
        self._frame_active = False
        self._planner_args: Optional[Tuple[Any, ...]] = None
        self._motion_args: Optional[Tuple[Any, ...]] = None
        self._bev_pos_reference: Any = None
        self._bev_pos_digest: Optional[str] = None
        self._manifest: Dict[str, Any] = {
            "schema_version": "native_cache_v1",
            "capture_profile": self.profile,
            "reference_prefix": self.reference_prefix,
            "compression": "none",
            "assets": {"bev_pos": {}},
            "boundaries": {
                "planner_replay": needs_planner_replay(self.profile),
                "motion_replay": needs_motion_replay(self.profile),
                "motion_track_box_frame": "lidar",
            },
            "frames": [],
        }
        self._write_manifest()
        self._worker_error: Optional[BaseException] = None
        self._worker_lock = threading.Lock()
        self._closed = False
        self._atexit_registered = False
        self._queue: Optional[queue.Queue] = None
        self._worker: Optional[threading.Thread] = None
        if self.async_write:
            self._queue = queue.Queue(maxsize=self.queue_size)
            # A daemon worker avoids hanging on SIGTERM; normal evaluator
            # shutdown calls close() explicitly and waits for every queued job.
            self._worker = threading.Thread(
                target=self._worker_loop,
                name="onsite-native-capture",
                daemon=True,
            )
            self._worker.start()
            # This is only a last-resort normal interpreter shutdown guard.
            # Runtime destroy() is the authoritative flush/error boundary.
            atexit.register(self._atexit_close)
            self._atexit_registered = True

    def _atexit_close(self) -> None:
        self.close()

    def _unregister_atexit(self) -> None:
        if self._atexit_registered:
            atexit.unregister(self._atexit_close)
            self._atexit_registered = False

    def _write_manifest(self) -> None:
        temporary = self.root / "manifest.json.tmp"
        temporary.write_text(json.dumps(self._manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
        os.replace(str(temporary), str(self.root / "manifest.json"))

    def _set_worker_error(self, error: BaseException) -> None:
        with self._worker_lock:
            if self._worker_error is None:
                self._worker_error = error

    def _get_worker_error(self) -> Optional[BaseException]:
        with self._worker_lock:
            return self._worker_error

    def _raise_worker_error(self) -> None:
        error = self._get_worker_error()
        if error is not None:
            raise RuntimeError("native capture background writer failed") from error

    def _discard_pending_jobs(self) -> None:
        if self._queue is None:
            return
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                return
            else:
                self._queue.task_done()

    def _worker_loop(self) -> None:
        assert self._queue is not None
        while True:
            job = self._queue.get()
            try:
                if job is None:
                    return
                result, command, step, planner_args, motion_args, bev_digest = job
                self._write_frame_sync(result, command, step, planner_args, motion_args, bev_digest)
            except BaseException as exc:
                self._set_worker_error(exc)
                self._discard_pending_jobs()
                return
            finally:
                self._queue.task_done()

    def _enqueue(self, job: Tuple[Any, Any, int, Optional[Tuple[Any, ...]], Optional[Tuple[Any, ...]], Optional[str]]) -> None:
        assert self._queue is not None
        while True:
            self._raise_worker_error()
            if self._worker is not None and not self._worker.is_alive():
                self._raise_worker_error()
                raise RuntimeError("native capture background writer stopped unexpectedly")
            try:
                self._queue.put(job, timeout=0.1)
                return
            except queue.Full:
                continue

    def flush(self) -> None:
        """Wait until all queued frames are durable and propagate writer errors."""
        if self._closed:
            self._raise_worker_error()
            return
        if self.async_write:
            assert self._queue is not None
            self._queue.join()
        self._raise_worker_error()

    def close(self) -> None:
        """Flush and stop the worker; safe to call repeatedly."""
        if self._closed:
            self._raise_worker_error()
            return
        self._unregister_atexit()
        try:
            if self.async_write:
                assert self._queue is not None
                self._queue.join()
                if self._worker is not None and self._worker.is_alive():
                    self._queue.put(None)
                    self._queue.join()
                    self._worker.join()
            self._raise_worker_error()
        finally:
            self._closed = True

    def begin_frame(self, heavy: bool) -> None:
        self._raise_worker_error()
        if self._closed:
            raise RuntimeError("native capture writer is closed")
        self._frame_active = bool(heavy)
        self._planner_args = None
        self._motion_args = None

    def capture_planner_forward(self, args: Sequence[Any]) -> None:
        self._raise_worker_error()
        if self._closed:
            raise RuntimeError("native capture writer is closed")
        if not self._frame_active:
            return
        _planner_values_from_args(args)
        self._planner_args = tuple(args)

    def capture_motion_forward(self, args: Sequence[Any]) -> None:
        self._raise_worker_error()
        if self._closed:
            raise RuntimeError("native capture writer is closed")
        if not self._frame_active:
            return
        _motion_values_from_args(args)
        self._motion_args = tuple(args)

    def _store_bev_pos(self, value: Any) -> str:
        # Retain one device tensor for an exact equality check. This avoids a
        # second H*W*C host copy per frame while rejecting a changed position
        # embedding rather than silently reusing a stale one.
        if self._bev_pos_reference is not None:
            reference = self._bev_pos_reference
            if hasattr(value, "detach"):
                import torch
                equal = (value.dtype == reference.dtype
                         and tuple(value.shape) == tuple(reference.shape)
                         and torch.equal(value, reference))
            else:
                equal = np.array_equal(np.asarray(value), reference)
            if not equal:
                raise RuntimeError("planner bev_pos changed within a frozen episode")
            assert self._bev_pos_digest is not None
            return self._bev_pos_digest
        array = _to_numpy(value, "planner_bev_pos")
        if array.nbytes > self.max_bytes:
            raise ValueError("planner bev_pos exceeds native capture size limit")
        digest = _array_digest(array)
        name = "bev_pos_{}.npy".format(digest)
        with (self.asset_root / name).open("xb") as stream:
            np.save(stream, array, allow_pickle=False)
        self._manifest["assets"]["bev_pos"][digest] = {
            "path": "assets/" + name,
            "dtype": array.dtype.str,
            "shape": list(array.shape),
            "nbytes": int(array.nbytes),
        }
        self._bev_pos_reference = (value.detach().clone() if hasattr(value, "detach")
                                   else np.array(array, copy=True))
        self._bev_pos_digest = digest
        return digest

    def _write_frame_sync(
        self, result: Mapping[str, Any], command: Any, step: int,
        planner_args: Optional[Tuple[Any, ...]], motion_args: Optional[Tuple[Any, ...]],
        bev_digest: Optional[str] = None,
    ) -> str:
        payload: Dict[str, np.ndarray] = {}
        if needs_diagnostics(self.profile):
            payload.update(build_perception_diagnostics(result))
        if needs_planner_replay(self.profile):
            if planner_args is None:
                raise RuntimeError("planner replay hook did not capture PlanningHeadSingleMode.forward args")
            values = _planner_values_from_args(planner_args)
            if bev_digest is None:
                bev_digest = self._store_bev_pos(values["planner_bev_pos"])
            payload.update(build_planner_replay(
                values["planner_bev_embed"], values["planner_bev_pos"],
                values["planner_sdc_traj_query"], values["planner_sdc_track_query"],
                values["planner_command"], occ_mask=values["planner_occ_mask"],
                include_bev_pos=False,
            ))
            payload["planner_bev_pos_sha256"] = np.frombuffer(bytes.fromhex(bev_digest), dtype=np.uint8)
        if needs_motion_replay(self.profile):
            if motion_args is None:
                raise RuntimeError("motion planner replay hook did not capture MotionHead.forward args")
            if planner_args is None:
                raise RuntimeError("motion planner replay requires planner forward args")
            planner_values = _planner_values_from_args(planner_args)
            motion_values = _motion_values_from_args(motion_args)
            if not _same_native_tensor(motion_values["motion_bev_embed"], planner_values["planner_bev_embed"]):
                raise RuntimeError("motion and planner BEV inputs differ within a frame")
            payload.update(build_motion_replay(
                motion_values["motion_track_query"], motion_values["motion_lane_query"],
                motion_values["motion_lane_query_pos"], motion_values["motion_track_bbox_results"],
            ))
        relative_name = "{:08d}.npz".format(int(step))
        path = self.root / relative_name
        write_payload(path, payload, max_bytes=self.max_bytes)
        self._manifest["frames"].append({
            "agent_step": int(step),
            "path": relative_name,
            "bev_pos_sha256": bev_digest,
            "motion_replay": needs_motion_replay(self.profile),
        })
        self._write_manifest()
        return "{}/{}".format(self.reference_prefix, relative_name)

    def write_frame(self, result: Mapping[str, Any], command: Any, step: int) -> Optional[str]:
        self._raise_worker_error()
        if self._closed:
            raise RuntimeError("native capture writer is closed")
        if not self._frame_active:
            return None
        planner_args = self._planner_args
        motion_args = self._motion_args
        bev_digest: Optional[str] = None
        if needs_planner_replay(self.profile):
            if planner_args is None:
                raise RuntimeError("planner replay hook did not capture PlanningHeadSingleMode.forward args")
            # Validate the frozen BEV position and surface changes immediately,
            # preserving the synchronous writer contract while the large frame
            # payload is serialized in the background.
            values = _planner_values_from_args(planner_args)
            bev_digest = self._store_bev_pos(values["planner_bev_pos"])
        if needs_motion_replay(self.profile) and motion_args is None:
            raise RuntimeError("motion planner replay hook did not capture MotionHead.forward args")
        # Planner-only captures do not need to retain the large model output
        # mapping after the callback returns. Diagnostic profiles still need it.
        queued_result = result if needs_diagnostics(self.profile) else {}
        job = (queued_result, command, int(step), planner_args, motion_args, bev_digest)
        if self.async_write:
            self._enqueue(job)
        else:
            self._write_frame_sync(*job)
        self._frame_active = False
        self._planner_args = None
        self._motion_args = None
        return "{}/{:08d}.npz".format(self.reference_prefix, int(step))


def load_planner_pos(root: Path, digest: np.ndarray) -> np.ndarray:
    """Load and verify a numeric content-addressed planner position asset."""
    digest = np.asarray(digest)
    if digest.dtype != np.uint8 or digest.shape != (32,):
        raise ValueError("planner_bev_pos_sha256 must be 32 uint8 bytes")
    hex_digest = digest.tobytes().hex()
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise FileNotFoundError(root)
    asset_root = root / "assets"
    path = asset_root / "bev_pos_{}.npy".format(hex_digest)
    if asset_root.is_symlink() or path.is_symlink() or not path.is_file():
        raise FileNotFoundError(path)
    array = _to_numpy(np.load(path, allow_pickle=False), "planner_bev_pos")
    if array.ndim != 4 or _array_digest(array) != hex_digest:
        raise ValueError("planner BEV position asset digest or shape mismatch: {}".format(path))
    return array


