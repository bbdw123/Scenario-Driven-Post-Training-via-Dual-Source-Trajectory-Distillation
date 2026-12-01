"""Select native supervision rows without copying or modifying training inputs."""
import argparse
import csv
import json
import math
import platform
import sys
import time
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import scipy
import yaml

if __package__:
    from .build_manifest import INVENTORY_SHA, ROUTE_XML_SHA, sha256, trajectory_loss
    from .selectors import baseline, features
else:
    from build_manifest import INVENTORY_SHA, ROUTE_XML_SHA, sha256, trajectory_loss
    from selectors import baseline, features


FIELDS = ("episode_id", "route_id", "scenario", "world_frame", "time", "clip", "role", "current")


def read_input(path, model, round_index):
    input_hash = sha256(path)
    with np.load(path, allow_pickle=False) as data:
        packet = {key: data[key] for key in data.files}
    if sha256(path) != input_hash:
        raise ValueError("input packet changed while reading")
    meta = json.loads(packet.pop("metadata").item())
    rows, target, mask = packet["rows"], packet["target"], packet["mask"]
    if (meta["schema_version"] != "native_selection_input_v1" or meta["model"] != model
            or meta["round_index"] != round_index or meta["inventory_sha256"] != INVENTORY_SHA
            or meta["route_xml_sha256"] != ROUTE_XML_SHA
            or rows.shape != (meta["source_count"], len(FIELDS))
            or packet["state"].shape != (len(rows), 3)
            or len({(x[0], x[3]) for x in rows}) != len(rows)):
        raise ValueError("input packet identity or sample index mismatch")
    c = rows[:, 6] == "teacher_takeover"
    if (not np.isin(rows[:, 6], ["teacher_takeover", "m0_anchor"]).all()
            or not np.isin(rows[:, 7], ["True", "False"]).all()
            or not np.isfinite(rows[:, 4].astype(float)).all()
            or any(meta["sources"][row[0]]["route_id"] != row[1] for row in rows)):
        raise ValueError("unknown supervision role or inconsistent source identity")
    loss = trajectory_loss(packet["m0"], target, mask)
    if (not np.array_equal(loss[c], packet["loss"][c]) or not np.isnan(packet["loss"][~c]).all()
            or not np.allclose(packet["m0"][~c].astype(np.float32), target[~c], rtol=0, atol=0)):
        raise ValueError("pointwise losses or unchanged M0 targets disagree with the projection")
    return meta, packet, input_hash


def coverage(rows, indices):
    selected = rows[indices]
    return {"samples": len(selected),
            **{FIELDS[i]: dict(sorted(Counter(selected[:, i]).items())) for i in (0, 1, 2, 5)}}


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n",
                    encoding="utf-8")


def indexes(path, rows, chosen, loss):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("row_index", "sample_id", *FIELDS, "m0_teacher_loss_m2"))
        for i in chosen:
            row = rows[i]
            writer.writerow((i, row[0] + ":" + row[3], *row, loss[i] if np.isfinite(loss[i]) else ""))


def select_role(name, candidates, frac, args, cfg, packet):
    if not len(candidates):
        if frac < 1:
            raise ValueError("no verified " + name + " samples for the requested compression")
        return [], {"status": "empty_native_role"}
    if frac == 1:
        return candidates.tolist(), {"status": "identity"}
    budget = int(Decimal(str(frac)) * len(candidates))
    if budget < 1:
        raise ValueError("budget rounds down to zero for " + name)
    begin = time.perf_counter()
    rows = packet["rows"][candidates]
    matrix, stats = features(packet["state"][candidates], packet["target"][candidates], packet["mask"][candidates])
    report = {"feature_seconds": time.perf_counter() - begin, "features": stats, "budget_floor": budget}
    started = time.perf_counter()
    metric, seed, quota = cfg["distance_metric"], cfg["selection_seed"], cfg["scenario_quota"]
    if name == "C" and args.method == "tmcoss":
        if __package__:
            from .tmcoss_selector import select_tmcoss
        else:
            from tmcoss_selector import select_tmcoss
        groups = [f"{episode}|{clip}|{math.floor(float(t)/cfg['segment_window_seconds'])}"
                  for episode, _, _, _, t, clip, _, _ in rows]
        choice, detail = select_tmcoss(
            matrix, packet["loss"][candidates], frac=frac, budget_mode=cfg["budget_mode"],
            rho=cfg["rho"], threshold=cfg["threshold"], solver=cfg["solver"],
            batch_size=cfg["batch_size"], max_memory=cfg["max_memory"],
            timeout_seconds=cfg["timeout_seconds"], distance_metric=metric, strata=rows[:, 2].tolist(),
            min_per_stratum=quota, redundancy_groups=groups,
            max_per_group=cfg["max_selected_per_window"], seed=seed)
        report["optimizer"] = detail
    else:
        method = args.method if name == "C" else "diversity"
        if name == "R":
            # Keep the observed scenario and speed mix; unknown speed has its own stratum.
            speeds = packet["state"][candidates, 0]
            labels = [(family, int(np.digitize(v, [0.1, 3.0, 8.0])) if np.isfinite(v) else -1)
                      for family, v in zip(rows[:, 2], speeds)]
        else:
            labels = list(zip(rows[:, 2], rows[:, 1]))
        choice = baseline(method, matrix, packet["loss"][candidates], labels, budget, seed, quota, metric)
        report["method"] = method
    selected = np.sort(candidates[np.asarray(choice, dtype=int)]).tolist()
    report["selection_seconds"] = time.perf_counter() - started
    if len(selected) != len(set(selected)):
        raise RuntimeError("selector produced duplicate rows")
    return selected, report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", choices=["uniad", "vad"], required=True)
    parser.add_argument("--round", type=int, default=1)
    parser.add_argument("--experiment")
    parser.add_argument("--frac-c", type=float)
    parser.add_argument("--frac-r", type=float)
    parser.add_argument("--method", choices=["tmcoss", "random", "loss", "diversity"], default="tmcoss")
    parser.add_argument("--pilot-route", action="append", default=[])
    args = parser.parse_args()
    started = time.perf_counter()
    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    if cfg["selection_mode"] != "offline_adapted":
        parser.error("online_native is not implemented")
    if cfg["feature_definition"] != "ego_dynamics_and_native_target_geometry_v1":
        parser.error("unsupported feature definition")
    if cfg["distance_metric"] not in {"euclidean", "cosine"} or cfg["segment_window_seconds"] <= 0:
        parser.error("unsupported distance metric or nonpositive time window")
    c, r = cfg["experiments"][args.experiment] if args.experiment else (cfg["frac_C"], cfg["frac_R"])
    c = c if args.frac_c is None else args.frac_c
    r = r if args.frac_r is None else args.frac_r
    if not cfg["retention_enabled"]:
        r = 1.0
    if not (0 < c <= 1 and 0 < r <= 1 and args.round > 0):
        parser.error("require 0 < frac_C, frac_R <= 1 and positive round")
    meta, packet, input_hash = read_input(args.input, args.model, args.round)
    rows = packet["rows"]
    candidates = np.ones(len(rows), dtype=bool)
    if args.pilot_route:
        if not set(args.pilot_route).issubset(set(rows[:, 1])):
            parser.error("pilot route is absent from the validated source index")
        candidates = np.isin(rows[:, 1], args.pilot_route)
    by_role = {key: np.flatnonzero(candidates & (rows[:, 6] == role)) for key, role in
               (("C", "teacher_takeover"), ("R", "m0_anchor"))}
    args.output.mkdir(parents=True, exist_ok=False)
    implementation = Path(__file__).resolve().parent
    report = dict(
        experiment=args.experiment, method=args.method, config=cfg,
        frac_C=c, frac_R=r, input_sha256=input_hash, input_metadata=meta,
        pilot_routes=args.pilot_route, original_native_counts=dict(C=int((rows[:, 6] == "teacher_takeover").sum()),
                                                               R=int((rows[:, 6] == "m0_anchor").sum())),
        dependency_versions=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                                 pyyaml=yaml.__version__),
        code_sha256={key: sha256(implementation / key) for key in
                     ("run_selection.py", "build_manifest.py", "selectors.py", "tmcoss_selector.py")
                     if (implementation / key).is_file()},
        config_sha256=sha256(args.config),
        before={role: coverage(rows, idx) for role, idx in by_role.items()},
    )
    try:
        if not len(by_role["C"]):
            raise ValueError("no verified C samples in the requested scope")
        if r < 1 and not len(by_role["R"]):
            raise ValueError("no verified R samples for the requested compression")
        cs, cr = select_role("C", by_role["C"], c, args, cfg, packet)
        rs, rr = select_role("R", by_role["R"], r, args, cfg, packet)
        if not cs or not any(rows[i, 7] == "True" for i in cs):
            raise ValueError("selection left no current-round corrective sample")
        result = {k: meta[k] for k in ("model", "round_index", "source_count",
                                       "native_manifest_sha256", "native_index_sha256", "native_arrays_sha256")}
        result.update(schema_version="distillation_selection_v1", C_selected=cs, R_selected=rs,
                      C_count=len(cs), R_count=len(rs), input_sha256=input_hash)
        write_json(args.output / "selection.json", result)
        for role, chosen in (("C", cs), ("R", rs)):
            indexes(args.output / (role + "_selected.csv"), rows, chosen, packet["loss"])
        report.update(status="complete", C=cr, R=rr, after={"C": coverage(rows, cs), "R": coverage(rows, rs)},
                      hashes={p.name: sha256(p) for p in args.output.iterdir()})
    except (ValueError, RuntimeError, ImportError, TimeoutError, MemoryError) as error:
        report.update(status="failed", reason=str(error))
    report["wall_seconds"] = time.perf_counter() - started
    write_json(args.output / "report.json", report)
    print(json.dumps({k: report[k] for k in ("status", "reason", "wall_seconds") if k in report}))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    sys.exit(main())
