#!/usr/bin/env python3
"""Analyze one posttraining_v1 batch and render auditable charts."""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Set, Tuple


def load_json(path: Path) -> Mapping[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("cannot read JSON: {}".format(path)) from exc
    if not isinstance(value, Mapping):
        raise ValueError("JSON root is not an object: {}".format(path))
    return value


def episode_paths(batch_root: Path) -> List[Path]:
    paths = sorted(batch_root.glob("*/episodes/*/episode.json"))
    if not paths:
        raise ValueError("no scene episode.json files under {}".format(batch_root))
    return paths


def counter_dict(values: Iterable[Any]) -> Dict[str, int]:
    return dict(sorted(Counter(str(value) for value in values).items()))


def as_bool(value: Any) -> bool:
    return value if isinstance(value, bool) else False


def score_value(document: Mapping[str, Any]) -> Optional[float]:
    value = document.get("total_score")
    if isinstance(value, (int, float)):
        return float(value)
    dimensions = document.get("dimensions")
    if isinstance(dimensions, Mapping):
        value = dimensions.get("score_composed")
        if isinstance(value, (int, float)):
            return float(value)
    return None


def canonical_capabilities(
    document: Mapping[str, Any],
    manifest_files: Set[str],
    manifest_status: str,
    manifest_missing_entries: int,
) -> Tuple[Dict[str, str], Dict[str, bool]]:
    """Derive current capability status from finalized artifacts only.

    Retired episode metadata flags are not consulted. Diagnostic
    candidate banks remain diagnostic until a formal target directory exists.
    """


    capture = document.get("capture")
    capture = capture if isinstance(capture, Mapping) else {}
    authority = str(document.get("control_authority", ""))
    teacher_observation = "teacher_observation.parquet" in manifest_files
    formal_teacher = any(
        name.startswith("teacher/") and name.endswith(".npz")
        for name in manifest_files
    )
    diagnostic_teacher = any(
        name.startswith("teacher_candidates/") and name.endswith(".npz")
        for name in manifest_files
    ) or any(
        name.startswith("teacher_candidate_scores") for name in manifest_files
    )
    student_output = any(
        name.startswith("student/") and name.endswith(".npz")
        for name in manifest_files
    )
    timeline = "timeline.parquet" in manifest_files
    model_input_refs = "model_input_refs_v1.parquet" in manifest_files
    actor_stream = "actor_state_stream_v1.parquet" in manifest_files
    camera_frames = any(name.startswith("rgb_sensor_frames/") for name in manifest_files)
    manifest_complete = manifest_status == "complete" and manifest_missing_entries == 0
    teacher_control = (
        "executed"
        if authority == "teacher_takeover" and teacher_observation
        else "shadow_observed"
        if capture.get("teacher_shadow_stream") or teacher_observation
        else "absent"
    )
    teacher_bank = (
        "formal"
        if formal_teacher
        else "diagnostic"
        if diagnostic_teacher
        else "absent"
    )
    selected_target = formal_teacher
    m0_reference = any(
        (name.startswith("m0/") or name.startswith("planning_references/"))
        and name.endswith(".npz")
        for name in manifest_files
    )
    formal_ready = bool(
        manifest_complete
        and timeline
        and model_input_refs
        and selected_target
    )
    status = {
        "teacher_control": teacher_control,
        "teacher_candidate_bank": teacher_bank,
        "teacher_selected_target": "present" if selected_target else "absent",
        "student_decoded_output": "present" if student_output else "absent",
        "m0_planning_reference": "present" if m0_reference else "absent",
        "formal_training_ready": "true" if formal_ready else "false",
    }
    flags = {
        "manifest_complete": manifest_complete,
        "rollout_capture_complete": manifest_complete and timeline,
        "forward_sensor_mapping_complete": model_input_refs and camera_frames,
        "observation_replay_inputs_complete": model_input_refs and camera_frames,
        "privileged_world_ready": actor_stream,
        "teacher_selected_target": selected_target,
        "student_decoded_output": student_output,
        "m0_planning_reference": m0_reference,
        "formal_training_ready": formal_ready,
    }
    return status, flags


def load_scores(experiments_root: Optional[Path], experiment_id: str) -> Dict[str, Dict[str, Any]]:
    if experiments_root is None:
        return {}
    matches = list(experiments_root.rglob(experiment_id))
    if len(matches) > 1:
        raise ValueError("multiple experiment directories match {}".format(experiment_id))
    if not matches:
        return {}
    score_dir = matches[0] / "report" / "closed_loop_scores"
    result: Dict[str, Dict[str, Any]] = {}
    for score_path in sorted(score_dir.glob("*.json")):
        document = load_json(score_path)
        namespace = str(document.get("evaluator_namespace", score_path.stem))
        result[namespace] = {
            "score": score_value(document),
            "status": str(document.get("score_status", "")),
            "route_outcome": str(document.get("route_outcome", "")),
            "whole_route_completed": as_bool(document.get("whole_route_completed")),
            "path": str(score_path),
        }
    return result


def _numeric_summary(values: List[float]) -> Dict[str, Any]:
    if not values:
        return {"count": 0, "mean": None, "std": None, "min": None,
                "p10": None, "p50": None, "p90": None, "max": None}
    ordered = sorted(values)
    def percentile(fraction: float) -> float:
        index = int(round((len(ordered) - 1) * fraction))
        return float(ordered[index])
    mean_value = sum(values) / len(values)
    variance = sum((value - mean_value) ** 2 for value in values) / len(values)
    return {
        "count": len(values),
        "mean": mean_value,
        "std": math.sqrt(variance),
        "min": ordered[0],
        "p10": percentile(0.10),
        "p50": percentile(0.50),
        "p90": percentile(0.90),
        "max": ordered[-1],
    }


def parquet_metrics(episode_dir: Path) -> Dict[str, Any]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError(
            "Parquet analysis requires pyarrow; use env/uniad-py38/bin/python"
        ) from exc

    metrics: Dict[str, Any] = {
        "tables": {},
        "missing_tables": [],
        "events_by_type": Counter(),
        "candidate_sources": Counter(),
        "frame_samples": [],
        "timeline_times": [],
        "timeline_model_forward": 0,
        "timeline_heavy_capture": 0,
        "context_rows": 0,
        "context_replay_available": 0,
        "actor_rows": 0,
        "actor_frames": set(),
        "actor_counts": Counter(),
        "actor_ego_rows": 0,
        "world_observer_frames": 0,
        "traffic_control_rows": 0,
        "model_input_refs": {},
        "model_input_ref_rows": 0,
        "history_complete_rows": 0,
        "history_missing_rows": 0,
        "history_lengths": [],
    }

    def table_rows(name: str, columns: Sequence[str]) -> List[Dict[str, Any]]:
        path = episode_dir / name
        if not path.exists():
            metrics["missing_tables"].append(name)
            return []
        parquet_file = pq.ParquetFile(path)
        metrics["tables"][name] = int(parquet_file.metadata.num_rows)
        available = set(parquet_file.schema_arrow.names)
        selected = [column for column in columns if column in available]
        if not selected:
            return []
        return pq.read_table(path, columns=selected).to_pylist()

    event_times: List[float] = []
    for row in table_rows("events.parquet", ["event_type", "carla_elapsed_seconds"]):
        event_type = str(row.get("event_type", "unknown"))
        metrics["events_by_type"][event_type] += 1
        value = row.get("carla_elapsed_seconds")
        if isinstance(value, (int, float)):
            event_times.append(float(value))

    timeline_by_step: Dict[Any, Dict[str, Any]] = {}
    for row in table_rows(
        "timeline.parquet",
        ["agent_step", "carla_elapsed_seconds", "model_forward", "heavy_capture_index"],
    ):
        step = row.get("agent_step")
        time_value = row.get("carla_elapsed_seconds")
        if isinstance(time_value, (int, float)):
            time_float = float(time_value)
            metrics["timeline_times"].append(time_float)
        else:
            time_float = None
        timeline_by_step[step] = {"time": time_float, "model_forward": row.get("model_forward") is True}
        if row.get("model_forward") is True:
            metrics["timeline_model_forward"] += 1
        if row.get("heavy_capture_index") is not None:
            metrics["timeline_heavy_capture"] += 1

    input_ref_columns = [
        "agent_step", "model_forward_id", "carla_world_frame",
        "cam_front_frame_id", "cam_front_left_frame_id", "cam_front_right_frame_id",
        "cam_back_frame_id", "cam_back_left_frame_id", "cam_back_right_frame_id",
        "history_forward_ids", "history_length", "history_complete",
    ]
    camera_columns = {
        "CAM_FRONT": "cam_front_frame_id",
        "CAM_FRONT_LEFT": "cam_front_left_frame_id",
        "CAM_FRONT_RIGHT": "cam_front_right_frame_id",
        "CAM_BACK": "cam_back_frame_id",
        "CAM_BACK_LEFT": "cam_back_left_frame_id",
        "CAM_BACK_RIGHT": "cam_back_right_frame_id",
    }
    for row in table_rows("model_input_refs_v1.parquet", input_ref_columns):
        agent_step = row.get("agent_step")
        if agent_step is None:
            continue
        history_raw = row.get("history_forward_ids")
        history_ids = []
        if isinstance(history_raw, (list, tuple)):
            try:
                history_ids = [int(value) for value in history_raw]
            except (TypeError, ValueError):
                history_ids = []
        camera_refs = {
            camera: row.get(column)
            for camera, column in camera_columns.items()
            if row.get(column) is not None
        }
        history_complete = bool(row.get("history_complete") is True and history_ids)
        input_ref = {
            "model_forward_id": row.get("model_forward_id"),
            "carla_world_frame": row.get("carla_world_frame"),
            "history_forward_ids": history_ids,
            "history_complete": history_complete,
            "consumed_frame_refs": camera_refs,
        }
        metrics["model_input_refs"][agent_step] = input_ref
        metrics["model_input_ref_rows"] += 1
        metrics["history_lengths"].append(len(history_ids))
        if history_complete and len(camera_refs) == len(camera_columns):
            metrics["history_complete_rows"] += 1
        else:
            metrics["history_missing_rows"] += 1

    candidate_groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for row in table_rows(
        "teacher_candidate_scores_v1.parquet",
        ["world_frame", "agent_step", "candidate_set_source", "score_total",
         "score_valid", "score_safety", "training_label_eligible"],
    ):
        key = (row.get("world_frame"), row.get("agent_step"))
        candidate_groups[key].append(row)
        source = str(row.get("candidate_set_source", "unknown"))
        metrics["candidate_sources"][source] += 1

    student_groups: Dict[Any, List[Dict[str, Any]]] = defaultdict(list)
    for row in table_rows(
        "student_trajectory_scores_v1.parquet",
        ["world_frame", "agent_step", "score_total", "score_valid", "score_safety",
         "training_label_eligible"],
    ):
        student_groups[(row.get("world_frame"), row.get("agent_step"))].append(row)

    actor_rows = table_rows("actor_state_stream_v1.parquet", ["world_frame", "is_ego"])
    for row in actor_rows:
        metrics["actor_rows"] += 1
        world_frame = row.get("world_frame")
        if world_frame is not None:
            metrics["actor_frames"].add(world_frame)
            metrics["actor_counts"][world_frame] += 1
        if row.get("is_ego") is True:
            metrics["actor_ego_rows"] += 1

    world_observer_rows = table_rows(
        "world_observer_index_v1.parquet", ["carla_world_frame"]
    )
    metrics["world_observer_frames"] = len(world_observer_rows)
    traffic_rows = table_rows(
        "traffic_control_stream_v1.parquet", ["carla_world_frame"]
    )
    metrics["traffic_control_rows"] = len(traffic_rows)

    for row in table_rows("teacher_context_index_v1.parquet", ["canonical_replay_available"]):
        metrics["context_rows"] += 1
        if row.get("canonical_replay_available") is True:
            metrics["context_replay_available"] += 1

    sample_keys = sorted(set(candidate_groups) | set(student_groups),
                         key=lambda item: (item[1] is None, item[1]))
    for key in sample_keys:
        world_frame, agent_step = key
        candidates = []
        sources = set()
        for row in candidate_groups.get(key, []):
            source = row.get("candidate_set_source")
            if source is not None:
                sources.add(str(source))
            score = row.get("score_total")
            if isinstance(score, (int, float)) and math.isfinite(float(score)):
                candidates.append(float(score))
        candidates.sort(reverse=True)
        students = [
            float(row["score_total"]) for row in student_groups.get(key, [])
            if isinstance(row.get("score_total"), (int, float))
            and math.isfinite(float(row["score_total"]))
        ]
        student_score = students[0] if students else None
        time_value = timeline_by_step.get(agent_step, {}).get("time")
        proximity = None
        if event_times and isinstance(time_value, (int, float)):
            distance = min(abs(time_value - event_time) for event_time in event_times)
            proximity = max(0.0, 1.0 - distance / 5.0)
        best = candidates[0] if candidates else None
        second = candidates[1] if len(candidates) > 1 else None
        margin = best - second if best is not None and second is not None else None
        spread = max(candidates) - min(candidates) if candidates else None
        safety_values = [
            float(row["score_safety"]) for row in student_groups.get(key, [])
            if isinstance(row.get("score_safety"), (int, float))
        ]
        input_ref = metrics["model_input_refs"].get(agent_step, {})
        history_ids = input_ref.get("history_forward_ids", [])
        consumed_frame_refs = input_ref.get("consumed_frame_refs", {})
        metrics["frame_samples"].append({
            "world_frame": world_frame,
            "target_forward": agent_step,
            "model_forward_id": input_ref.get("model_forward_id"),
            "history_forward_ids": history_ids,
            "history_complete": bool(input_ref.get("history_complete")),
            "consumed_frame_refs": consumed_frame_refs,
            "input_ref_available": bool(input_ref),
            "carla_elapsed_seconds": time_value,
            "teacher_best_proxy_score": best,
            "teacher_second_proxy_score": second,
            "teacher_score_margin": margin,
            "teacher_candidate_spread": spread,
            "candidate_count": len(candidates),
            "candidate_set_source": ",".join(sorted(sources)),
            "student_proxy_score": student_score,
            "student_safety_score": safety_values[0] if safety_values else None,
            "proxy_advantage": best - student_score if best is not None and student_score is not None else None,
            "event_proximity": proximity,
            "interaction_density": metrics["actor_counts"].get(world_frame, 0),
            "context_replay_available": metrics["context_replay_available"] > 0,
            "model_forward": timeline_by_step.get(agent_step, {}).get("model_forward", False),
        })

    timeline_times = metrics["timeline_times"]
    metrics["event_times"] = event_times
    metrics["timeline"] = {
        "rows": metrics["tables"].get("timeline.parquet", 0),
        "model_forward_rows": metrics["timeline_model_forward"],
        "heavy_capture_rows": metrics["timeline_heavy_capture"],
        "world_observer_frames": metrics["world_observer_frames"],
        "traffic_control_rows": metrics["traffic_control_rows"],
        "model_input_ref_rows": metrics["model_input_ref_rows"],
        "history_complete_rows": metrics["history_complete_rows"],
        "history_missing_rows": metrics["history_missing_rows"],
        "history_max_length": max(metrics["history_lengths"]) if metrics["history_lengths"] else 0,
        "time_start": min(timeline_times) if timeline_times else None,
        "time_end": max(timeline_times) if timeline_times else None,
        "simulated_seconds": (max(timeline_times) - min(timeline_times))
        if timeline_times else None,
    }
    metrics["context_replay_ratio"] = (
        metrics["context_replay_available"] / metrics["context_rows"]
        if metrics["context_rows"] else None
    )
    metrics["actor_unique_frames"] = len(metrics["actor_frames"])
    metrics["events_by_type"] = dict(sorted(metrics["events_by_type"].items()))
    metrics["candidate_sources"] = dict(sorted(metrics["candidate_sources"].items()))
    del metrics["timeline_times"]
    del metrics["actor_frames"]
    del metrics["actor_counts"]
    del metrics["model_input_refs"]
    del metrics["history_lengths"]
    return metrics


def parse_episode(
    episode_json: Path,
    experiments_root: Optional[Path],
) -> Dict[str, Any]:
    episode_dir = episode_json.parent
    document = load_json(episode_json)
    identity = document.get("identity")
    run_identity = document.get("run_identity")
    schema = document.get("schema")
    if not isinstance(identity, Mapping):
        raise ValueError("{} has no identity object".format(episode_json))
    if not isinstance(run_identity, Mapping):
        raise ValueError("{} has no run_identity object".format(episode_json))
    if not isinstance(schema, Mapping):
        raise ValueError("{} has no schema object".format(episode_json))

    teacher = document.get("teacher")
    student = document.get("student")
    evaluator = document.get("evaluator")

    files = [path for path in episode_dir.rglob("*") if path.is_file()]
    top_level_bytes = Counter()
    top_level_files = Counter()
    for path in files:
        relative = path.relative_to(episode_dir)
        category = relative.parts[0] if relative.parts else "."
        top_level_bytes[category] += path.stat().st_size
        top_level_files[category] += 1

    manifest_path = episode_dir / "manifest.json"
    manifest_status = "missing"
    manifest_entries = 0
    manifest_missing = 0
    if manifest_path.exists():
        manifest = load_json(manifest_path)
        manifest_status = str(manifest.get("status", "unknown"))
        entries = manifest.get("files", [])
        if isinstance(entries, list):
            manifest_entries = len(entries)
            for entry in entries:
                if not isinstance(entry, Mapping):
                    manifest_missing += 1
                    continue
                relative = entry.get("file")
                if not isinstance(relative, str) or not (episode_dir / relative).is_file():
                    manifest_missing += 1

    manifest_files = {
        str(path.relative_to(episode_dir))
        for path in files
    }
    capability_status, capability_flags = canonical_capabilities(
        document, manifest_files, manifest_status, manifest_missing
    )
    experiment_id = str(run_identity.get("experiment_id", ""))
    return {
        "episode_id": str(identity.get("episode_id", episode_dir.name)),
        "experiment_id": experiment_id,
        "repeat": int(run_identity.get("repeat", -1)),
        "seed": int(identity.get("seed", -1)),
        "route_id": str(identity.get("route_id", "")),
        "scene": episode_json.parents[2].name,
        "scenario_family": str(identity.get("scenario_family", "")),
        "town": str(identity.get("town", "")),
        "schema_version": str(schema.get("schema_version", "")),
        "evaluator_namespace": str(
            evaluator.get("namespace", "") if isinstance(evaluator, Mapping) else ""
        ),
        "generator_version": str(schema.get("generator_version", "")),
        "teacher_version": str(
            teacher.get("teacher_version", "") if isinstance(teacher, Mapping) else ""
        ),
        "teacher_control_backend": str(
            teacher.get("control_backend_version", "")
            if isinstance(teacher, Mapping) else ""
        ),
        "student_runner_variant": str(
            student.get("runner_variant", "") if isinstance(student, Mapping) else ""
        ),
        "manifest_status": manifest_status,
        "manifest_entries": manifest_entries,
        "manifest_missing_entries": manifest_missing,
        "file_count": len(files),
        "bytes": sum(path.stat().st_size for path in files),
        "top_level_bytes": dict(top_level_bytes),
        "top_level_files": dict(top_level_files),
        "capability_status": capability_status,
        "capability_flags": capability_flags,
        "scores": load_scores(experiments_root, experiment_id),
        "parquet": parquet_metrics(episode_dir),
    }


def _clip(value: Optional[float], lower: float = 0.0, upper: float = 1.0) -> Optional[float]:
    if value is None:
        return None
    return max(lower, min(upper, float(value)))


def build_training_analysis(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    samples: List[Dict[str, Any]] = []
    quality_rows: List[Dict[str, Any]] = []
    root_cause_rows: List[Dict[str, Any]] = []
    family_stats: Dict[str, Dict[str, Any]] = defaultdict(lambda: {
        "episodes": 0, "usable_episodes": 0, "forward_count": 0,
        "candidate_frames": 0, "event_count": 0, "training_ready_episodes": 0,
        "root_causes": Counter(), "roles": Counter(), "important_windows": 0,
    })
    all_advantages: List[float] = []
    all_importance: List[float] = []
    all_candidate_counts: List[float] = []
    all_student_scores: List[float] = []
    all_teacher_scores: List[float] = []
    all_teacher_confidences: List[float] = []
    family_advantages: Dict[str, List[float]] = defaultdict(list)
    family_confidences: Dict[str, List[float]] = defaultdict(list)
    all_event_types: Counter = Counter()

    for record in records:
        metrics = record["parquet"]
        family = record["scenario_family"]
        family_stats[family]["episodes"] += 1
        family_stats[family]["forward_count"] += metrics["timeline"]["model_forward_rows"]
        family_stats[family]["candidate_frames"] += len(metrics["frame_samples"])
        family_stats[family]["event_count"] += sum(metrics["events_by_type"].values())
        all_event_types.update(metrics["events_by_type"])
        core_ready = (
            record["manifest_status"] == "complete"
            and record["manifest_missing_entries"] == 0
            and all(record["capability_flags"].get(key, False) for key in (
                "forward_sensor_mapping_complete", "observation_replay_inputs_complete",
                "privileged_world_ready", "rollout_capture_complete"))
        )
        if core_ready:
            family_stats[family]["usable_episodes"] += 1
        teacher_ready = record["capability_flags"].get("formal_training_ready", False)
        if teacher_ready:
            family_stats[family]["training_ready_episodes"] += 1
        root_cause = "unknown"
        root_evidence = (
            "compact student tracking, motion, map and occupancy outputs are unavailable; "
            "planning proxy evidence cannot establish an upstream root cause"
        )
        family_stats[family]["root_causes"][root_cause] += 1
        root_cause_rows.append({
            "episode_id": record["episode_id"],
            "failure_category": family,
            "repeat": record["repeat"],
            "earliest_likely_failure": root_cause,
            "diagnosis_confidence": 0.0,
            "diagnosis_evidence": root_evidence,
        })
        quality_rows.append({
            "episode_id": record["episode_id"],
            "route_id": record["route_id"],
            "scenario_family": family,
            "repeat": record["repeat"],
            "town": record["town"],
            "seed": record["seed"],
            "manifest_status": record["manifest_status"],
            "manifest_missing_entries": record["manifest_missing_entries"],
            "file_count": record["file_count"],
            "bytes": record["bytes"],
            "timeline_rows": metrics["timeline"]["rows"],
            "actual_forward_rows": metrics["timeline"]["model_forward_rows"],
            "heavy_capture_rows": metrics["timeline"]["heavy_capture_rows"],
            "duration_seconds": metrics["timeline"]["simulated_seconds"],
            "carla_frame_count": metrics["timeline"]["rows"],
            "actual_forward_rows": metrics["timeline"]["model_forward_rows"],
            "world_observer_frame_count": metrics["world_observer_frames"],
            "privileged_world_frame_count": metrics["world_observer_frames"],
            "traffic_control_rows": metrics["traffic_control_rows"],
            "model_input_ref_rows": metrics["timeline"]["model_input_ref_rows"],
            "history_complete_rows": metrics["timeline"]["history_complete_rows"],
            "history_missing_rows": metrics["timeline"]["history_missing_rows"],
            "history_max_length": metrics["timeline"]["history_max_length"],
            "teacher_frame_rows": len(metrics["frame_samples"]),
            "actor_rows": metrics["actor_rows"],
            "actor_unique_frames": metrics["actor_unique_frames"],
            "events": sum(metrics["events_by_type"].values()),
            "canonical_replay_ratio": metrics["context_replay_ratio"],
            "formal_training_ready": teacher_ready,
            "capability_status_json": json.dumps(
                record["capability_status"], ensure_ascii=False, sort_keys=True
            ),
            "usable_for_analysis": core_ready,
            "missing_tables_json": json.dumps(metrics["missing_tables"], ensure_ascii=False),
        })

        previous_step: Optional[int] = None
        for frame in sorted(metrics["frame_samples"], key=lambda item: (
            item["target_forward"] is None, item["target_forward"])):
            teacher_score = frame["teacher_best_proxy_score"]
            student_score = frame["student_proxy_score"]
            advantage = frame["proxy_advantage"]
            if teacher_score is None or student_score is None:
                continue
            margin = frame["teacher_score_margin"]
            spread = frame["teacher_candidate_spread"]
            margin_confidence = _clip((margin or 0.0) / 100.0)
            spread_confidence = 1.0 - _clip((spread or 100.0) / 100.0)
            teacher_confidence = _clip(0.7 * (margin_confidence or 0.0) + 0.3 * spread_confidence)
            planning_error = _clip((100.0 - student_score) / 100.0)
            advantage_norm = _clip(max(0.0, advantage or 0.0) / 100.0)
            event_proximity = frame["event_proximity"] or 0.0
            interaction_density = _clip(frame["interaction_density"] / 20.0) or 0.0
            step = frame["target_forward"]
            novelty = 1.0 if previous_step is None or step is None else _clip(abs(step - previous_step) / 20.0)
            previous_step = step
            importance = _clip(
                0.35 * (advantage_norm or 0.0)
                + 0.20 * (planning_error or 0.0)
                + 0.20 * (teacher_confidence or 0.0)
                + 0.10 * event_proximity
                + 0.05 * interaction_density
                + 0.10 * (novelty or 0.0)
            ) or 0.0
            if teacher_confidence < 0.20:
                role = "ambiguous_teacher"
            elif advantage >= 10.0:
                role = "strong_correction"
            elif advantage > 0.0:
                role = "weak_correction"
            else:
                role = "anchor"
            family_stats[family]["roles"][role] += 1
            all_advantages.append(float(advantage))
            all_importance.append(float(importance))
            all_candidate_counts.append(float(frame["candidate_count"]))
            all_student_scores.append(float(student_score))
            all_teacher_scores.append(float(teacher_score))
            all_teacher_confidences.append(float(teacher_confidence))
            family_advantages[family].append(float(advantage))
            family_confidences[family].append(float(teacher_confidence))
            history_available = bool(
                frame.get("input_ref_available")
                and frame.get("history_complete")
                and frame.get("history_forward_ids")
                and len(frame.get("consumed_frame_refs", {})) == 6
            )
            model_forward_id = frame.get("model_forward_id")
            history_forward_json = json.dumps(
                frame.get("history_forward_ids", []), separators=(",", ":")
            )
            consumed_refs_json = json.dumps(
                frame.get("consumed_frame_refs", {}), sort_keys=True, separators=(",", ":")
            )
            samples.append({
                "episode_id": record["episode_id"],
                "failure_category": family,
                "repeat": record["repeat"],
                "target_forward": step,
                "target_forward_id": model_forward_id if model_forward_id is not None else step,
                "history_forward_ids": history_forward_json,
                "consumed_frame_refs": consumed_refs_json,
                "history_ids_available": history_available,
                "sample_role": role,
                "training_importance": importance,
                "teacher_confidence": teacher_confidence,
                "proxy_advantage": advantage,
                "student_proxy_score": student_score,
                "teacher_best_proxy_score": teacher_score,
                "candidate_count": frame["candidate_count"],
                "teacher_second_score": frame["teacher_second_proxy_score"],
                "teacher_score_margin": margin,
                "teacher_candidate_spread": spread,
                "student_teacher_mean_distance": None,
                "student_teacher_max_distance": None,
                "endpoint_distance": None,
                "lateral_disagreement": None,
                "longitudinal_disagreement": None,
                "tracking_error": None,
                "motion_error": None,
                "planning_error": planning_error * 100.0,
                "tracking_error_score": None,
                "motion_error_score": None,
                "planning_error_score": planning_error * 100.0,
                "risk_score": (100.0 - frame["student_safety_score"])
                if frame["student_safety_score"] is not None else None,
                "event_proximity": event_proximity,
                "interaction_density": frame["interaction_density"],
                "novelty_score": novelty,
                "data_quality_score": 1.0 if core_ready else 0.0,
                "earliest_failure": root_cause,
                "diagnosis_confidence": 0.0,
                "diagnosis_evidence": root_evidence,
                "teacher_target_ref": "",
                "student_ref": "student_trajectory_scores_v1.parquet#agent_step={}".format(step),
                "eligible_for_planning_training": bool(teacher_ready and history_available),
                "eligible_for_motion_training": False,
                "eligible_for_tracking_training": False,
                "eligible_for_replay": bool(frame["context_replay_available"]),
                "canonical_replay_available": bool(frame["context_replay_available"]),
                "carla_elapsed_seconds": frame["carla_elapsed_seconds"],
            })

    sample_by_episode: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sample in samples:
        sample_by_episode[sample["episode_id"]].append(sample)
    important_windows: List[Dict[str, Any]] = []
    for episode_id, episode_samples in sample_by_episode.items():
        selected_steps: List[int] = []
        ranked = sorted(episode_samples, key=lambda item: item["training_importance"], reverse=True)
        for sample in ranked:
            step = sample["target_forward"]
            if step is None or all(abs(step - previous) >= 10 for previous in selected_steps):
                selected_steps.append(step)
                selected = dict(sample)
                selected["window_index"] = len(selected_steps) - 1
                selected["window_role"] = "peak"
                selected["selection_reason"] = "importance_nms_10_forward_steps"
                important_windows.append(selected)
    for sample in samples:
        family_stats[sample["failure_category"]]["important_windows"] = sum(
            window["failure_category"] == sample["failure_category"] for window in important_windows
        )

    for family, values in family_stats.items():
        values["root_causes"] = dict(values["root_causes"])
        values["roles"] = dict(values["roles"])

    teacher_vs_student_by_family = {}
    for family in sorted(family_advantages):
        advantages = family_advantages[family]
        confidences = family_confidences[family]
        teacher_vs_student_by_family[family] = {
            "proxy_advantage": _numeric_summary(advantages),
            "positive_advantage_fraction": (
                sum(value > 0 for value in advantages) / len(advantages)
                if advantages else None
            ),
            "teacher_confidence": _numeric_summary(confidences),
        }
    repeat_consistency = {}
    for family in sorted(family_stats):
        rows = [row for row in root_cause_rows if row["failure_category"] == family]
        causes = sorted({row["earliest_likely_failure"] for row in rows})
        repeat_consistency[family] = {
            "repeat_count": len(rows),
            "root_causes": causes,
            "consistent": len(causes) == 1 and len(rows) == 3,
            "interpretation": (
                "all repeats share the same observed diagnosis" if len(causes) == 1
                else "category label is not a confirmed common model root cause"
            ),
        }
    root_cause_totals = Counter(
        row["earliest_likely_failure"] for row in root_cause_rows
    )

    role_counts = Counter(sample["sample_role"] for sample in samples)
    summary = {
        "usable_episode_count": sum(values["usable_episodes"] for values in family_stats.values()),
        "episode_count": len(records),
        "actual_forward_count": sum(record["parquet"]["timeline"]["model_forward_rows"] for record in records),
        "teacher_frame_count": sum(len(record["parquet"]["frame_samples"]) for record in records),
        "event_count": sum(sum(record["parquet"]["events_by_type"].values()) for record in records),
        "important_window_count": len(important_windows),
        "raw_training_sample_count": len(samples),
        "training_ready_sample_count": sum(sample["eligible_for_planning_training"] for sample in samples),
        "strong_correction_count": sum(sample["sample_role"] == "strong_correction" for sample in samples),
        "weak_correction_count": sum(sample["sample_role"] == "weak_correction" for sample in samples),
        "ambiguous_teacher_count": sum(sample["sample_role"] == "ambiguous_teacher" for sample in samples),
        "history_available_sample_count": sum(sample["history_ids_available"] for sample in samples),
        "anchor_count": role_counts.get("anchor", 0),
        "training_pools": {
            "correction_candidate": role_counts.get("strong_correction", 0) + role_counts.get("weak_correction", 0),
            "anchor_replay_candidate": role_counts.get("anchor", 0),
            "ambiguous_review": role_counts.get("ambiguous_teacher", 0),
            "training_ready": sum(sample["eligible_for_planning_training"] for sample in samples),
        },
        "split_policy": {
            "unit": "episode/route/repeat",
            "strategy": "leave_one_repeat_out",
            "random_frame_split": False,
            "reason": "temporal neighbours from one episode must not cross train and validation",
        },
        "teacher_vs_student": {
            "student_proxy_score": _numeric_summary(all_student_scores),
            "teacher_best_proxy_score": _numeric_summary(all_teacher_scores),
            "proxy_advantage": _numeric_summary(all_advantages),
            "positive_advantage_fraction": (
                sum(value > 0 for value in all_advantages) / len(all_advantages)
                if all_advantages else None
            ),
        },
        "candidate_count": _numeric_summary(all_candidate_counts),
        "training_importance": _numeric_summary(all_importance),
        "teacher_confidence": _numeric_summary(all_teacher_confidences),
        "teacher_vs_student_by_family": teacher_vs_student_by_family,
        "events_by_type": dict(sorted(all_event_types.items())),
        "root_cause_totals": dict(sorted(root_cause_totals.items())),
        "root_cause_distribution": {family: values["root_causes"] for family, values in sorted(family_stats.items())},
        "family_stats": {family: values for family, values in sorted(family_stats.items())},
        "repeat_consistency": repeat_consistency,
        "analysis_limits": [
            "tracking/motion/map/occupancy task outputs are unavailable in these raw episodes",
            "proxy advantage is not RL advantage and is not official closed-loop score",
            "model_input_refs_v1 supplies target_forward_id, history_forward_ids and six-camera consumed_frame_refs",
            "formal planning training requires an explicit formal Teacher target; diagnostic candidates are evidence only",
        ],
        "recommendation": {
            "planning_only_baseline": "Use as a diagnostic candidate pool only; formal selector and teacher_target_ref gate are still required.",
            "selective_multi_head": "Do not unfreeze tracking, motion, map or occupancy from this batch alone; the required outputs are unavailable.",
            "m1": "Build a correction pool from strong/weak samples after a formal TeacherSelector produces teacher_target_ref.",
            "m2": "Use replay and selective distillation after anchor outputs are available; history_forward_ids are already present, and old planning must never be distilled on a failure frame.",
            "bev_encoder": "No evidence in this batch justifies unfreezing the BEV encoder.",
        },
    }
    return {
        "summary": summary,
        "samples": samples,
        "important_windows": important_windows,
        "quality_rows": quality_rows,
        "root_cause_rows": root_cause_rows,
    }


def write_parquet_rows(rows: List[Dict[str, Any]], path: Path) -> None:
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as exc:
        raise RuntimeError("writing analysis Parquet requires pyarrow") from exc
    if rows:
        table = pa.Table.from_pylist(rows)
    else:
        table = pa.table({"empty": pa.array([], type=pa.string())})
    temporary = path.with_suffix(path.suffix + ".tmp")
    pq.write_table(table, temporary, compression="zstd")
    os.replace(temporary, path)


def require_plotting():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as exc:
        raise RuntimeError(
            "chart generation requires matplotlib; use env/uniad-py38/bin/python"
        ) from exc
    return plt


def save_bar(plt, labels: List[str], values: List[float], title: str, ylabel: str,
             path: Path, color: str, horizontal: bool = False) -> None:
    width = max(10.0, min(24.0, 0.55 * max(1, len(labels)) + 5.0))
    height = 8.0 if not horizontal else max(7.0, 0.42 * max(1, len(labels)) + 2.0)
    fig, ax = plt.subplots(figsize=(width, height), constrained_layout=True)
    if horizontal:
        positions = list(range(len(labels)))
        ax.barh(positions, values, color=color)
        ax.set_yticks(positions)
        ax.set_yticklabels(labels, fontsize=13)
        ax.invert_yaxis()
        for index, value in enumerate(values):
            ax.text(value, index, " {:.2f}".format(value), va="center", fontsize=12)
    else:
        ax.bar(range(len(labels)), values, color=color)
        ax.set_xticks(range(len(labels)))
        ax.set_xticklabels(labels, rotation=38, ha="right", fontsize=12)
        for index, value in enumerate(values):
            ax.text(index, value, "{:.2f}".format(value), ha="center", va="bottom", fontsize=11)
    ax.set_title(title, fontsize=19, pad=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.grid(axis="y" if not horizontal else "x", alpha=0.25)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_heatmap(plt, capability_coverage: Mapping[str, Mapping[str, int]], path: Path) -> None:
    keys = list(capability_coverage)
    matrix = [[capability_coverage[key]["true"], capability_coverage[key]["false"]] for key in keys]
    fig, ax = plt.subplots(figsize=(10, max(6.0, 0.45 * len(keys) + 2.5)),
                           constrained_layout=True)
    image = ax.imshow(matrix, cmap="RdYlGn", aspect="auto")
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["true", "false"], fontsize=14)
    ax.set_yticks(range(len(keys)))
    ax.set_yticklabels(keys, fontsize=12)
    for row in range(len(matrix)):
        for col in range(2):
            ax.text(col, row, str(matrix[row][col]), ha="center", va="center", fontsize=13)
    ax.set_title("Episode capability coverage", fontsize=19, pad=14)
    fig.colorbar(image, ax=ax, shrink=0.8, label="episode count")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_histogram(plt, values: List[float], title: str, xlabel: str, path: Path) -> None:
    bins = min(16, max(5, len(values)))
    fig, ax = plt.subplots(figsize=(11, 7), constrained_layout=True)
    ax.hist(values, bins=bins, color="#3b8c8c", edgecolor="white")
    ax.set_title(title, fontsize=19, pad=14)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel("episode count", fontsize=14)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_donut(plt, labels: List[str], values: List[float], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 8), constrained_layout=True)
    wedges, _, _ = ax.pie(
        values,
        labels=None,
        autopct=lambda value: "{:.0f}%".format(value) if value >= 4 else "",
        startangle=90,
        counterclock=False,
        wedgeprops={"width": 0.42, "edgecolor": "white"},
        textprops={"fontsize": 13},
    )
    ax.legend(wedges, ["{} ({})".format(label, int(value)) for label, value in zip(labels, values)],
              loc="center left", bbox_to_anchor=(1.0, 0.5), fontsize=12, frameon=False)
    ax.set_title(title, fontsize=19, pad=14)
    fig.savefig(path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def save_boxplot(plt, groups: List[List[float]], labels: List[str], title: str,
                 ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 8), constrained_layout=True)
    ax.boxplot(groups, labels=labels, patch_artist=True,
               boxprops={"facecolor": "#9ecae1", "alpha": 0.85},
               medianprops={"color": "#8b0000", "linewidth": 2.0})
    ax.set_title(title, fontsize=19, pad=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.tick_params(axis="x", labelsize=12, rotation=28)
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_violin(plt, groups: List[List[float]], labels: List[str], title: str,
                ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(12, 8), constrained_layout=True)
    parts = ax.violinplot(groups, showmeans=True, showmedians=True, widths=0.82)
    for body in parts["bodies"]:
        body.set_facecolor("#b83280")
        body.set_edgecolor("#5b164f")
        body.set_alpha(0.65)
    ax.set_title(title, fontsize=19, pad=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=12, rotation=28, ha="right")
    ax.grid(axis="y", alpha=0.25)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_family_points(plt, grouped: Mapping[str, List[float]], title: str, path: Path) -> None:
    labels = sorted(grouped)
    means = [sum(grouped[label]) / len(grouped[label]) for label in labels]
    lows = [min(grouped[label]) for label in labels]
    highs = [max(grouped[label]) for label in labels]
    positions = list(range(len(labels)))
    fig, ax = plt.subplots(figsize=(14, 9), constrained_layout=True)
    ax.vlines(positions, lows, highs, color="#718096", linewidth=2.0, alpha=0.75)
    ax.scatter(positions, means, color="#b83280", s=90, zorder=3, label="mean")
    ax.set_xticks(positions)
    ax.set_xticklabels(labels, fontsize=12, rotation=38, ha="right")
    ax.set_ylabel("route score", fontsize=14)
    ax.set_title(title, fontsize=19, pad=14)
    ax.grid(axis="y", alpha=0.25)
    ax.legend(fontsize=12)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_ranked_points(plt, values_by_label: Mapping[str, float], title: str,
                       xlabel: str, path: Path) -> None:
    labels = sorted(values_by_label, key=lambda label: values_by_label[label], reverse=True)
    values = [float(values_by_label[label]) for label in labels]
    fig, ax = plt.subplots(figsize=(14, max(8.0, 0.36 * len(labels) + 2.5)),
                           constrained_layout=True)
    positions = list(range(len(labels)))
    ax.hlines(positions, [0.0] * len(labels), values, color="#a0aec0", linewidth=2.0)
    ax.scatter(values, positions, color="#2b6cb0", s=72, zorder=3)
    ax.set_yticks(positions)
    ax.set_yticklabels(labels, fontsize=12)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_title(title, fontsize=19, pad=14)
    ax.grid(axis="x", alpha=0.25)
    for position, value in zip(positions, values):
        ax.text(value, position, " {:.0f}".format(value), va="center", fontsize=10)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_scatter(plt, x_values: List[float], y_values: List[float], title: str,
                 xlabel: str, ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(11, 8), constrained_layout=True)
    ax.scatter(x_values, y_values, s=22, alpha=0.35, color="#286090", edgecolors="none")
    ax.set_title(title, fontsize=19, pad=14)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.set_ylabel(ylabel, fontsize=14)
    ax.grid(alpha=0.25)
    fig.savefig(path, dpi=220)
    plt.close(fig)


def save_timeline(plt, samples: List[Dict[str, Any]], event_times: List[float],
                 episode_id: str, path: Path) -> None:
    ordered = sorted(
        [sample for sample in samples if sample.get("carla_elapsed_seconds") is not None],
        key=lambda sample: float(sample["carla_elapsed_seconds"]),
    )
    if not ordered:
        return
    times = [float(sample["carla_elapsed_seconds"]) for sample in ordered]
    student = [float(sample["student_proxy_score"]) for sample in ordered]
    teacher = [float(sample["teacher_best_proxy_score"]) for sample in ordered]
    advantage = [float(sample["proxy_advantage"]) for sample in ordered]
    importance = [float(sample["training_importance"]) * 100.0 for sample in ordered]
    fig, (score_ax, signal_ax) = plt.subplots(2, 1, figsize=(14, 9), sharex=True,
                                               gridspec_kw={"height_ratios": [2, 1]},
                                               constrained_layout=True)
    score_ax.plot(times, student, color="#286090", linewidth=1.6, label="Student proxy")
    score_ax.plot(times, teacher, color="#b83280", linewidth=1.6, label="Teacher best proxy")
    score_ax.plot(times, advantage, color="#d97706", linewidth=1.2, alpha=0.85, label="Teacher - Student")
    for event_time in event_times:
        score_ax.axvline(float(event_time), color="#c53030", alpha=0.18, linewidth=1.0)
    score_ax.set_ylabel("proxy score / advantage", fontsize=14)
    score_ax.set_title("Representative interaction timeline: {}".format(episode_id), fontsize=19, pad=14)
    score_ax.legend(fontsize=12, ncol=3, loc="upper left")
    score_ax.grid(alpha=0.25)
    signal_ax.plot(times, importance, color="#2f855a", linewidth=1.7, label="importance x100")
    signal_ax.fill_between(times, importance, 0.0, color="#9ae6b4", alpha=0.35)
    signal_ax.set_xlabel("CARLA elapsed seconds", fontsize=14)
    signal_ax.set_ylabel("importance", fontsize=14)
    signal_ax.grid(alpha=0.25)
    signal_ax.legend(fontsize=12, loc="upper left")
    fig.savefig(path, dpi=220)
    plt.close(fig)


def render_charts(records: List[Dict[str, Any]], summary: Mapping[str, Any],
                  figure_dir: Path, training_data: Mapping[str, Any]) -> None:
    plt = require_plotting()
    figure_dir.mkdir(parents=True, exist_ok=True)

    family = Counter(record["scenario_family"] for record in records)
    save_donut(plt, list(family), [family[key] for key in family],
               "Scenario family coverage", figure_dir / "scenario_family_coverage.png")
    save_heatmap(plt, summary["capability_coverage"], figure_dir / "capability_coverage.png")

    artifact_bytes = Counter()
    artifact_files = Counter()
    per_artifact_bytes: Dict[str, List[float]] = defaultdict(list)
    per_artifact_files: Dict[str, List[float]] = defaultdict(list)
    for record in records:
        artifact_bytes.update(record["top_level_bytes"])
        artifact_files.update(record["top_level_files"])
        for name, value in record["top_level_bytes"].items():
            per_artifact_bytes[name].append(value / (1024 ** 2))
        for name, value in record["top_level_files"].items():
            per_artifact_files[name].append(value)
    save_bar(plt, list(artifact_bytes),
             [artifact_bytes[key] / (1024 ** 2) for key in artifact_bytes],
             "Storage by episode artifact", "MiB",
             figure_dir / "storage_by_artifact.png", "#805ad5", horizontal=True)
    save_bar(plt, list(artifact_files), [artifact_files[key] for key in artifact_files],
             "File count by episode artifact", "file count",
             figure_dir / "files_by_artifact.png", "#d97706", horizontal=True)
    artifact_labels = sorted(per_artifact_bytes)
    save_boxplot(plt, [per_artifact_bytes[key] for key in artifact_labels], artifact_labels,
                 "Per-episode artifact size spread", "MiB",
                 figure_dir / "artifact_size_boxplot.png")

    save_boxplot(plt, [[record["bytes"] / (1024 ** 2) for record in records]], ["episode"],
                 "Episode size distribution", "MiB",
                 figure_dir / "episode_size_boxplot.png")
    save_boxplot(plt, [[record["file_count"] for record in records]], ["episode"],
                 "Episode file-count distribution", "files per episode",
                 figure_dir / "episode_file_count_boxplot.png")

    teacher = Counter(record["teacher_version"] for record in records)
    save_donut(plt, list(teacher), [teacher[key] for key in teacher],
               "Teacher version coverage", figure_dir / "teacher_version_coverage.png")
    backend = Counter(record["teacher_control_backend"] for record in records)
    save_donut(plt, list(backend), [backend[key] for key in backend],
               "Teacher control backend coverage",
               figure_dir / "teacher_control_backend_coverage.png")

    training_samples = list(training_data["samples"])
    event_counts = summary["training_analysis"].get("events_by_type", {})
    if event_counts:
        save_donut(plt, list(event_counts), [event_counts[key] for key in event_counts],
                   "Failure event coverage", figure_dir / "failure_event_coverage.png")
    root_causes = summary["training_analysis"].get("root_cause_totals", {})
    if root_causes:
        save_donut(plt, list(root_causes), [root_causes[key] for key in root_causes],
                   "Earliest root-cause evidence coverage", figure_dir / "root_cause_distribution.png")
    windows_by_family = {
        family: stats["important_windows"]
        for family, stats in summary["training_analysis"].get("family_stats", {}).items()
    }
    if windows_by_family:
        save_ranked_points(plt, windows_by_family,
                           "Temporal deduplication: important windows by family",
                           "important windows after NMS",
                           figure_dir / "important_windows_by_family.png")
    roles = Counter(sample["sample_role"] for sample in training_samples)
    if roles:
        save_donut(plt, list(roles), [roles[key] for key in roles],
                   "Training sample roles", figure_dir / "training_sample_roles.png")
    advantages = [float(sample["proxy_advantage"]) for sample in training_samples
                  if sample["proxy_advantage"] is not None]
    importances = [float(sample["training_importance"]) for sample in training_samples]
    candidate_counts = [float(sample["candidate_count"])
                        for sample in training_samples]
    candidate_spreads = [float(sample["teacher_candidate_spread"] or 0.0)
                         for sample in training_samples]
    if advantages:
        save_violin(plt, [advantages], ["proxy advantage"],
                    "Teacher minus Student proxy advantage", "score difference",
                    figure_dir / "proxy_advantage_violin.png")
        save_histogram(plt, advantages, "Proxy advantage distribution", "teacher - student",
                       figure_dir / "proxy_advantage_distribution.png")
    if importances:
        save_histogram(plt, importances, "Training importance distribution", "importance [0, 1]",
                       figure_dir / "training_importance_distribution.png")
    if candidate_counts:
        save_histogram(plt, candidate_counts, "Teacher candidate count distribution",
                       "candidate count", figure_dir / "teacher_candidate_count_distribution.png")
    if candidate_spreads:
        save_boxplot(plt, [candidate_spreads], ["candidate spread"],
                     "Teacher candidate spread", "score spread",
                     figure_dir / "teacher_candidate_spread_boxplot.png")
    student_values = [float(sample["student_proxy_score"]) for sample in training_samples
                      if sample["student_proxy_score"] is not None and sample["teacher_best_proxy_score"] is not None]
    teacher_values = [float(sample["teacher_best_proxy_score"]) for sample in training_samples
                      if sample["student_proxy_score"] is not None and sample["teacher_best_proxy_score"] is not None]
    if student_values:
        save_scatter(plt, student_values, teacher_values,
                     "Student versus best Teacher proxy score",
                     "Student proxy score", "Teacher best proxy score",
                     figure_dir / "student_teacher_proxy_scatter.png")

    score_names = sorted({namespace for record in records for namespace in record["scores"]})
    for namespace in score_names:
        values_by_family: Dict[str, List[float]] = defaultdict(list)
        values: List[float] = []
        for record in records:
            score = record["scores"].get(namespace, {}).get("score")
            if isinstance(score, (int, float)):
                values.append(float(score))
                values_by_family[record["scenario_family"]].append(float(score))
        if values:
            safe_name = namespace.replace("/", "_")
            save_violin(plt, [values], [namespace],
                        "{} score distribution".format(namespace), "route score",
                        figure_dir / "{}_score_violin.png".format(safe_name))
            save_family_points(plt, values_by_family,
                               "{} score by scenario family".format(namespace),
                               figure_dir / "{}_score_by_family.png".format(safe_name))

    sample_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for sample in training_samples:
        sample_groups[sample["episode_id"]].append(sample)
    record_by_episode = {record["episode_id"]: record for record in records}
    ranked_episode_ids = sorted(
        sample_groups,
        key=lambda episode_id: (
            len(sample_groups[episode_id]),
            sum(float(item["proxy_advantage"]) for item in sample_groups[episode_id]),
        ),
        reverse=True,
    )[:3]
    for index, episode_id in enumerate(ranked_episode_ids):
        record = record_by_episode.get(episode_id)
        if record is None:
            continue
        safe_episode = "".join(char if char.isalnum() else "_" for char in episode_id)
        save_timeline(
            plt, sample_groups[episode_id], record["parquet"].get("event_times", []),
            episode_id, figure_dir / "timeline_{}_{}.png".format(index + 1, safe_episode),
        )


def render_markdown(summary: Mapping[str, Any], figure_names: Sequence[str]) -> str:
    lines = [
        "# Batch analysis",
        "",
        "- batch: {}".format(summary["batch_id"]),
        "- scope: {}".format(summary["batch_root"]),
        "- generated_at_utc: {}".format(summary["generated_at_utc"]),
        "- raw episodes remain immutable; this is a batch sidecar.",
        "- teacher collection label: {} (version provenance is recorded; no trust judgement is inferred).".format(
            summary.get("teacher_collection_label", "unreported")
        ),
        "",
        "## Counts",
        "",
        "| field | value |",
        "|---|---:|",
    ]
    for key, value in summary["counts"].items():
        lines.append("| {} | {} |".format(key, value))
    lines.extend(["", "## Distributions", "", "| field | values |", "|---|---|"])
    for key in (
        "schema_versions", "evaluator_namespaces", "generator_versions",
        "teacher_versions", "teacher_control_backends", "teacher_collection_label",
        "student_runner_variants", "scenario_families", "manifest_statuses",
    ):
        lines.append("| {} | {} |".format(key, json.dumps(summary[key], ensure_ascii=False)))
    lines.extend(["", "## Capability coverage", "", "| field | true | false |", "|---|---:|---:|"])
    for key, value in summary["capability_coverage"].items():
        lines.append("| {} | {} | {} |".format(key, value["true"], value["false"]))
    if summary.get("warnings"):
        lines.extend(["", "## Warnings", ""])
        lines.extend("- {}".format(item) for item in summary["warnings"])
    if summary.get("score_summary"):
        lines.extend(["", "## Available scorecard summaries", "", "| namespace | count | mean | p50 |", "|---|---:|---:|---:|"])
        for namespace, score_data in summary["score_summary"].items():
            overall = score_data["overall"]
            lines.append("| {} | {} | {:.3f} | {:.3f} |".format(
                namespace, overall["count"], overall["mean"] or 0.0, overall["p50"] or 0.0))
    training = summary.get("training_analysis", {})
    if training:
        lines.extend(["", "## Training-oriented analysis", "", "| field | value |", "|---|---:|"])
        for key in ("usable_episode_count", "actual_forward_count", "teacher_frame_count",
                     "important_window_count", "raw_training_sample_count",
                     "history_available_sample_count", "training_ready_sample_count",
                     "strong_correction_count",
                     "weak_correction_count", "ambiguous_teacher_count"):
            lines.append("| {} | {} |".format(key, training.get(key)))
        lines.extend(["", "Teacher confidence and repeat consistency:", ""])
        lines.append("- teacher_confidence: {}".format(json.dumps(training.get("teacher_confidence"), ensure_ascii=False)))
        lines.append("- root_cause_totals: {}".format(json.dumps(training.get("root_cause_totals"), ensure_ascii=False)))
        for family, value in training.get("repeat_consistency", {}).items():
            lines.append("- {}: repeats={}, consistent={}, causes={}".format(
                family, value["repeat_count"], value["consistent"],
                ",".join(value["root_causes"])))
        lines.extend(["", "Training recommendation:", ""])
        for key, value in training.get("recommendation", {}).items():
            lines.append("- **{}**: {}".format(key, value))
    lines.extend(["", "## Figures", ""])
    lines.extend("- figures/{}".format(name) for name in figure_names)
    lines.extend([
        "",
        "The sidecar writes episode_quality_v1.parquet, training_sample_manifest_v1.parquet, "
        "important_windows_v1.parquet and failure_category_root_cause_v1.parquet. "
        "It does not hash every raw file, read sensor pixels, or infer official scores; "
        "scorecards are included only when --experiments-root is provided.",
        "",
    ])
    return "\n".join(lines)


def analyze_batch(batch_root: Path, output_dir: Optional[Path] = None,
                  experiments_root: Optional[Path] = None) -> Dict[str, Any]:
    batch_root = batch_root.resolve()
    if not batch_root.is_dir():
        raise ValueError("batch root is not a directory: {}".format(batch_root))
    output_dir = (output_dir or batch_root / "analysis" / "results").resolve()
    try:
        output_dir.relative_to(batch_root)
    except ValueError as exc:
        raise ValueError("analysis output must stay inside batch root") from exc
    if experiments_root is not None:
        experiments_root = experiments_root.resolve()
        if not experiments_root.is_dir():
            raise ValueError("experiments root is not a directory: {}".format(experiments_root))

    records: List[Dict[str, Any]] = []
    invalid: List[Dict[str, str]] = []
    for path in episode_paths(batch_root):
        try:
            records.append(parse_episode(path, experiments_root))
        except ValueError as exc:
            invalid.append({"path": str(path.relative_to(batch_root)), "error": str(exc)})
    if not records:
        raise ValueError("all episode records are invalid under {}".format(batch_root))

    capability_keys = sorted({
        key for record in records for key in record["capability_flags"]
    })
    capability_coverage = {
        key: {
            "true": sum(record["capability_flags"].get(key, False) for record in records),
            "false": sum(not record["capability_flags"].get(key, False) for record in records),
        }
        for key in capability_keys
    }
    scene_ids = {record["scene"] for record in records}
    artifact_names = {key for record in records for key in record["top_level_bytes"]}
    collecting_root = batch_root / ".collecting"
    collecting_staging_present = collecting_root.is_dir() and any(collecting_root.iterdir())
    summary: Dict[str, Any] = {
        "analysis_schema_version": "batch_analysis_v2",
        "batch_id": batch_root.name,
        "batch_root": str(batch_root),
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "collecting_marker_present": collecting_staging_present,
        "invalid_episodes": invalid,
        "counts": {
            "episode_count": len(records),
            "route_count": len({record["route_id"] for record in records}),
            "scene_count": len(scene_ids),
            "file_count": sum(record["file_count"] for record in records),
            "bytes": sum(record["bytes"] for record in records),
            "manifest_missing_entries": sum(
                record["manifest_missing_entries"] for record in records
            ),
            "formal_training_ready_count": sum(
                record["capability_flags"]["formal_training_ready"] for record in records
            ),
        },
        "schema_versions": counter_dict(record["schema_version"] for record in records),
        "evaluator_namespaces": counter_dict(record["evaluator_namespace"] for record in records),
        "generator_versions": counter_dict(record["generator_version"] for record in records),
        "teacher_versions": counter_dict(record["teacher_version"] for record in records),
        "teacher_control_backends": counter_dict(record["teacher_control_backend"] for record in records),
        "teacher_collection_label": "v3+v4_mixed" if len({
            record["teacher_control_backend"] for record in records
        }) > 1 else "single_teacher_backend",
        "student_runner_variants": counter_dict(record["student_runner_variant"] for record in records),
        "scenario_families": counter_dict(record["scenario_family"] for record in records),
        "manifest_statuses": counter_dict(record["manifest_status"] for record in records),
        "capability_coverage": capability_coverage,
        "top_level_bytes": {
            name: sum(record["top_level_bytes"].get(name, 0) for record in records)
            for name in sorted(artifact_names)
        },
        "scores_available": sorted({
            namespace for record in records for namespace in record["scores"]
        }),
        "warnings": [],
    }
    if summary["collecting_marker_present"]:
        summary["warnings"].append(
            "batch has active .collecting staging entries; do not claim collection finalized"
        )
    if summary["counts"]["formal_training_ready_count"] < summary["counts"]["episode_count"]:
        summary["warnings"].append(
            "not all episodes have an explicit formal Teacher target; diagnostic evidence remains non-training"
        )
    score_values: Dict[str, List[float]] = defaultdict(list)
    score_values_by_family: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        for namespace, score_record in record["scores"].items():
            score = score_record.get("score")
            if isinstance(score, (int, float)):
                score_values[namespace].append(float(score))
                score_values_by_family[namespace][record["scenario_family"]].append(float(score))
    summary["score_summary"] = {
        namespace: {
            "overall": _numeric_summary(values),
            "by_family": {
                family: _numeric_summary(family_values)
                for family, family_values in sorted(score_values_by_family[namespace].items())
            },
        }
        for namespace, values in sorted(score_values.items())
    }
    training_data = build_training_analysis(records)
    summary["training_analysis"] = training_data["summary"]
    if training_data["summary"]["training_ready_sample_count"] == 0:
        summary["warnings"].append(
            "no training-ready correction sample; keep this batch as candidate evidence until selector/teacher_target_ref gates pass"
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    figure_dir = output_dir / "figures"
    render_charts(records, summary, figure_dir, training_data)
    write_parquet_rows(training_data["quality_rows"], output_dir / "episode_quality_v1.parquet")
    write_parquet_rows(training_data["samples"], output_dir / "training_sample_manifest_v1.parquet")
    write_parquet_rows(training_data["important_windows"], output_dir / "important_windows_v1.parquet")
    write_parquet_rows(training_data["root_cause_rows"], output_dir / "failure_category_root_cause_v1.parquet")
    analysis = training_data["summary"]
    recommendation_lines = [
        "# Stage-1 training recommendations", "",
        "This report is generated from the current batch and is evidence-bound. "
        "It records version provenance without judging Teacher trustworthiness.", "",
        "## Direct conclusions", "",
        "- Episodes: {}/{} usable for structural analysis; manifest gaps: {}.".format(
            analysis["usable_episode_count"], analysis["episode_count"],
            summary["counts"]["manifest_missing_entries"]),
        "- Actual UniAD forward rows: {}; Teacher frame rows: {}; world observer frames are retained per episode.".format(
            analysis["actual_forward_count"], analysis["teacher_frame_count"]),
        "- Raw paired proxy samples: {}; temporal NMS windows: {}; reduction: {:.1f}%.".format(
            analysis["raw_training_sample_count"], analysis["important_window_count"],
            100.0 * (1.0 - analysis["important_window_count"] / analysis["raw_training_sample_count"])
            if analysis["raw_training_sample_count"] else 0.0),
        "- Strong corrections: {} ({:.1f}%); weak corrections: {}; ambiguous Teacher feature: {}.".format(
            analysis["strong_correction_count"],
            100.0 * analysis["strong_correction_count"] / analysis["raw_training_sample_count"]
            if analysis["raw_training_sample_count"] else 0.0,
            analysis["weak_correction_count"], analysis["ambiguous_teacher_count"]),
        "- Teacher collection label: {}. Per-episode versions and control backends are preserved in the quality table.".format(
            summary.get("teacher_collection_label", "unreported")),
        "- Root-cause distribution: {}; task-head diagnosis remains unavailable where compact outputs are absent.".format(
            json.dumps(analysis["root_cause_totals"], ensure_ascii=False)),
        "",
        "## Proxy comparison", "",
        "- Teacher best proxy: {}".format(json.dumps(analysis["teacher_vs_student"]["teacher_best_proxy_score"], ensure_ascii=False)),
        "- Student proxy: {}".format(json.dumps(analysis["teacher_vs_student"]["student_proxy_score"], ensure_ascii=False)),
        "- Teacher minus Student proxy: {}; positive fraction: {:.2%}.".format(
            json.dumps(analysis["teacher_vs_student"]["proxy_advantage"], ensure_ascii=False),
            analysis["teacher_vs_student"]["positive_advantage_fraction"] or 0.0),
        "- These are scorer-relative proxy features, not RL advantage and not official closed-loop scores.",
        "- Available route score namespaces: {}.".format(
            ", ".join(sorted(summary.get("score_summary", {}))) or "none"),
        "",
        "## Per-family triage", "",
        "| family | episodes | forward | candidate frames | important windows | strong/weak/ambiguous | proxy advantage mean | positive fraction | confidence mean | repeats |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|",
    ]
    family_stats = analysis["family_stats"]
    by_family = analysis["teacher_vs_student_by_family"]
    for family in sorted(family_stats):
        fs = family_stats[family]
        roles = fs.get("roles", {})
        fam_proxy = by_family.get(family, {})
        repeat = analysis["repeat_consistency"].get(family, {})
        recommendation_lines.append(
            "| {} | {} | {} | {} | {} | {}/{}/{} | {:.2f} | {:.1%} | {:.3f} | {}/{} |".format(
                family, fs["episodes"], fs["forward_count"], fs["candidate_frames"],
                fs["important_windows"], roles.get("strong_correction", 0),
                roles.get("weak_correction", 0), roles.get("ambiguous_teacher", 0),
                fam_proxy.get("proxy_advantage", {}).get("mean") or 0.0,
                fam_proxy.get("positive_advantage_fraction") or 0.0,
                fam_proxy.get("teacher_confidence", {}).get("mean") or 0.0,
                repeat.get("repeat_count", 0), len(repeat.get("root_causes", []))),
        )
    recommendation_lines.extend([
        "",
        "The final column is repeat count / distinct observed root-cause labels. All current labels are `unknown` because the raw batch does not contain compact student tracking/motion/map/occupancy outputs; this is an evidence boundary, not a model judgement.",
        "",
        "## Training pools and split", "",
        "- correction_candidate: {} (strong + weak); anchor_replay_candidate: {}; ambiguous_review: {}; training_ready: {}.".format(
            analysis["training_pools"]["correction_candidate"],
            analysis["training_pools"]["anchor_replay_candidate"],
            analysis["training_pools"]["ambiguous_review"],
            analysis["training_pools"]["training_ready"]),
        "- Use `{}` at the episode/route/repeat level. Never random-split adjacent frames; keep each episode wholly in one split.".format(
            analysis["split_policy"]["strategy"]),
        "- model_input_refs_v1 supplies history_forward_ids and six-camera consumed_frame_refs for {}/{} paired samples; temporal input eligibility is present. Formal training eligibility remains gated only by an explicit formal Teacher target.".format(
            analysis["history_available_sample_count"], analysis["raw_training_sample_count"]),
        "",
        "## M1 / M2 recommendation", "",
        "- M1: use strong/weak correction candidates only after a formal TeacherSelector writes teacher_target_ref; keep current raw candidate scores as audit evidence.",
        "- M1 scope: planning-only diagnostic first. Do not infer tracking or motion supervision from a planning proxy.",
        "- M2: add replay and selective self-distillation after anchor outputs are present; history_forward_ids and six-camera consumed refs are already available, and old planning must never be distilled on a failure frame.",
        "- No evidence in this batch supports unfreezing tracking, motion, map, occupancy, BEV encoder, or image backbone.",
        "",
        "## Highest-value ablations", "",
        "1. planning head only vs planning head + replay.",
        "2. strong correction only vs strong + weak correction.",
        "3. importance-weighted samples vs uniform correction sampling.",
        "4. leave-one-repeat-out selection with and without selective retention on anchors.",
        "5. formal TeacherSelector score threshold / margin threshold sensitivity.",
        "",
        "## Evidence limits", "",
    ])
    for key, value in analysis["recommendation"].items():
        recommendation_lines.append("- **{}**: {}".format(key, value))
    recommendation_lines.extend(["", "The sidecar is reproducible and deletable; it never modifies immutable raw episodes.", ""])
    summary["figure_files"] = sorted(path.name for path in figure_dir.glob("*"))
    summary_path = output_dir / "batch_summary.json"
    json_tmp = summary_path.with_suffix(".json.tmp")
    json_text = json.dumps(summary, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    json_tmp.write_text(json_text, encoding="utf-8")
    os.replace(json_tmp, summary_path)
    # One human-readable report contains every batch statistic and recommendation.
    report_path = output_dir / "dataset_analysis_report_v1.md"
    report_tmp = report_path.with_suffix(".md.tmp")
    report_text = render_markdown(summary, summary["figure_files"]).rstrip() + "\n\n"
    report_text += "\n".join(recommendation_lines[2:]).rstrip() + "\n"
    report_tmp.write_text(report_text, encoding="utf-8")
    os.replace(report_tmp, report_path)
    # Stable JSON name used by downstream dataset packaging and the Stage-1 reader.
    (output_dir / "dataset_summary_v1.json").write_text(json_text, encoding="utf-8")
    # Remove Markdown names emitted by older analyzer revisions so statistics cannot split.
    for stale_name in (
        "batch_summary.md", "dataset_summary_v1.md", "training_recommendations.md",
        "readiness_coverage.png",
    ):
        stale_path = output_dir / stale_name
        if stale_path.exists():
            stale_path.unlink()
    return summary


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-root", required=True, type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--experiments-root", type=Path,
                        help="optional matching experiments batch for official scorecards")
    args = parser.parse_args(argv)
    try:
        summary = analyze_batch(args.batch_root, args.output_dir, args.experiments_root)
    except (OSError, RuntimeError, ValueError) as exc:
        print("batch analysis failed: {}".format(exc), file=sys.stderr)
        return 2
    print(json.dumps({
        "batch_id": summary["batch_id"],
        "episodes": summary["counts"]["episode_count"],
        "figures": len(summary["figure_files"]),
        "output": str((args.output_dir or args.batch_root / "analysis" / "results").resolve()),
    }, ensure_ascii=False, sort_keys=True))
    return 2 if summary["invalid_episodes"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
