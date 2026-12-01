"""An independent bounded LP implementation of the offline TMCOSS adaptation."""

from collections import Counter
from collections.abc import Mapping
from decimal import Decimal
from hashlib import sha256
import math
from time import perf_counter

import numpy as np
from scipy import sparse
from scipy.optimize import linprog
from scipy.spatial.distance import cdist
from scipy.special import expit


def _distances(incoming, representatives, metric):
    distance = cdist(incoming, representatives, metric=metric)
    if metric == "cosine":
        old_zero = ~np.any(representatives, axis=1)
        new_zero = ~np.any(incoming, axis=1)
        distance[new_zero, :] = 1.0
        distance[:, old_zero] = 1.0
        distance[np.ix_(new_zero, old_zero)] = 0.0
        np.clip(distance, 0.0, 2.0, out=distance)
    if incoming is representatives:
        np.fill_diagonal(distance, 0.0)
    if not np.isfinite(distance).all():
        raise ValueError("Pairwise dissimilarities contain nonfinite values")
    scale = float(distance.max())
    if scale:
        distance /= scale
    return distance, scale


def _memory_estimate(rows, old_count):
    # Includes working copies of sparse/index arrays and a reserve for HiGHS.
    # Solver internals can exceed this estimate. This is a preflight bound.
    return 384 * rows * (rows + old_count) + 1024 * (rows + old_count)


def _process_peak_rss():
    try:
        import resource
    except ImportError:
        try:
            import psutil
        except ImportError:
            return None
        return getattr(psutil.Process().memory_info(), "peak_wset", None)
    import sys
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return int(peak if sys.platform == "darwin" else peak * 1024)


def _size_ratio(entries, frac):
    return Decimal(str(frac)) * entries


def _solve_batch(distance, losses, cap, old_count, threshold, rho, solver, deadline, norm):
    rows, columns = distance.shape
    assignment_count = rows * columns
    assignments = np.arange(assignment_count, dtype=np.int64).reshape(rows, columns)
    new_assignments = assignments[:, old_count:].ravel()
    rewards = assignment_count + np.arange(columns, dtype=np.int64)
    activation = assignment_count + columns + np.arange(rows, dtype=np.int64)
    variables = assignment_count + columns + (rows if norm == "inf" else 0)

    def matrix(row_parts, col_parts, value_parts, shape):
        return sparse.coo_matrix(
            (np.concatenate(value_parts), (np.concatenate(row_parts), np.concatenate(col_parts))),
            shape=shape,
        ).tocsc()

    eq = matrix(
        [np.repeat(np.arange(rows), columns)], [assignments.ravel()],
        [np.ones(assignment_count)], (rows, variables),
    )
    row_parts = [np.tile(np.arange(columns), rows), np.arange(columns)]
    col_parts = [assignments.ravel(), rewards]
    value_parts = [-np.ones(assignment_count), np.full(columns, threshold)]
    right = np.zeros(columns + (rows * rows if norm == "inf" else 0) + 1)
    right[-1] = cap
    if norm == "inf":
        links = columns + np.arange(rows * rows)
        row_parts.extend([links, links])
        col_parts.extend([new_assignments, np.tile(activation, rows)])
        value_parts.extend([np.ones(rows * rows), -np.ones(rows * rows)])
        budget_columns = activation
    else:
        budget_columns = new_assignments
    row_parts.append(np.full(len(budget_columns), len(right) - 1))
    col_parts.append(budget_columns)
    value_parts.append(np.ones(len(budget_columns)))
    ub = matrix(row_parts, col_parts, value_parts, (len(right), variables))

    cost = np.zeros(variables)
    cost[:assignment_count] = rho * distance.ravel() / rows
    cost[rewards] = -(1 - rho) * losses / rows
    remaining = deadline - perf_counter()
    if remaining <= 0:
        raise TimeoutError("TMCOSS time limit reached before solve")
    started = perf_counter()
    result = linprog(
        cost, A_ub=ub, b_ub=right, A_eq=eq, b_eq=np.ones(rows), bounds=(0, 1),
        method=solver, options={"time_limit": remaining},
    )
    solve_seconds = perf_counter() - started
    if result.status == 1:
        raise TimeoutError(f"TMCOSS solver limit reached: {result.message}")
    if not result.success or result.x is None:
        raise RuntimeError(f"TMCOSS solver status {result.status}: {result.message}")
    soft = result.x[:assignment_count].reshape(rows, columns)
    mass = soft.sum(axis=0)
    usage = soft[:, old_count:].max(axis=0) if norm == "inf" else mass[old_count:]
    if abs(soft.sum(axis=1) - 1).max() > 1e-6 or usage.sum() > cap + 1e-6:
        raise RuntimeError("TMCOSS solver returned assignments outside the LP constraints")
    return soft.argmax(axis=1), mass[old_count:], usage, {
        "incoming": rows,
        "existing": old_count,
        "assignment_variables": assignment_count,
        "optimization_variables": variables,
        "optimizer_budget": cap,
        "continuous_budget_usage": float(usage.sum()),
        "status": int(result.status),
        "solver_message": str(result.message),
        "objective": float(result.fun),
        "pairwise_term": float(np.sum(distance * soft) / rows),
        "pointwise_reward": float(np.dot(losses, np.minimum(1.0, mass / threshold)) / rows),
        "solve_seconds": solve_seconds,
    }


def _requirements(strata, min_per_stratum):
    if isinstance(min_per_stratum, Mapping):
        quotas = dict(min_per_stratum)
    else:
        quotas = dict.fromkeys(strata, min_per_stratum)
    if any(type(value) is not int or value < 0 for value in quotas.values()):
        raise ValueError("Scenario quotas must be nonnegative integers")
    return {key: value for key, value in quotas.items() if value}


def _ordered_discrete(order, strata, quotas, groups, cap, target, fixed):
    available = Counter(strata[index] for index in order)
    if any(available[key] < count for key, count in quotas.items()) or sum(quotas.values()) > target:
        raise ValueError("Scenario quota exceeds the budget or available discrete candidates")
    chosen = set()
    group_counts = Counter()
    needed = dict(quotas)

    if quotas:
        for index in order:
            key = strata[index]
            group = groups[index]
            if needed.get(key, 0) and (cap is None or group_counts[group] < cap):
                chosen.add(index)
                needed[key] -= 1
                group_counts[group] += 1
        if any(needed.values()):
            raise ValueError("Scenario quota and redundancy caps are jointly infeasible")

    for index in order:
        if len(chosen) == target:
            break
        group = groups[index]
        if index not in chosen and (cap is None or group_counts[group] < cap):
            chosen.add(index)
            group_counts[group] += 1
    if fixed and len(chosen) != target:
        raise ValueError("Fixed budget exceeds capacity under the redundancy caps")
    return sorted(map(int, chosen))


def select_tmcoss(
    features, losses, *, frac, budget_mode="fixed", rho=0.5, threshold=0.9,
    solver="highs", batch_size=128, max_memory=256 * 1024**2, timeout_seconds=60,
    distance_metric="euclidean", strata=None, min_per_stratum=0, redundancy_groups=None,
    max_per_group=None, seed=0, existing_features=None, existing_losses=None, group_norm="inf",
):
    """Select positional indices from a validated corrective pool and return solver evidence.

    The distance matrix is dense inside each bounded batch. Independent batching
    limits cross-batch representative relations. The published threshold reward
    and relaxed representative assignments are optimized in every batch.
    """
    started = perf_counter()
    features = np.asarray(features, dtype=np.float64)
    losses = np.asarray(losses, dtype=np.float64)
    if features.ndim != 2 or not all(features.shape) or not np.isfinite(features).all():
        raise ValueError("Incoming features must be a finite nonempty two-dimensional array")
    size = len(features)
    if losses.shape != (size,) or not np.isfinite(losses).all() or np.any(losses < 0):
        raise ValueError("Corrective losses must be finite, nonnegative, and aligned to features")
    if type(frac) is bool or not 0 < frac <= 1 or not 0 <= rho <= 1 or not 0 < threshold <= 1:
        raise ValueError("Invalid fraction, pairwise weight, or threshold")
    if budget_mode not in ("fixed", "fixed_budget", "native", "native_upper"):
        raise ValueError("Choose fixed or native_upper budget mode")
    fixed = budget_mode in ("fixed", "fixed_budget")
    if solver not in ("highs", "highs-ipm", "highs-ds"):
        raise ValueError("Supported TMCOSS solvers are highs, highs-ipm, and highs-ds")
    if distance_metric not in ("euclidean", "sqeuclidean", "cosine"):
        raise ValueError("Supported distances are euclidean, sqeuclidean, and cosine")
    if (type(batch_size) is not int or batch_size < 1 or type(max_memory) is not int
            or max_memory < 1 or not math.isfinite(timeout_seconds) or timeout_seconds <= 0):
        raise ValueError("Batch size, memory bound, and timeout must be positive")
    if group_norm not in ("inf", "1") or (fixed and group_norm == "1"):
        raise ValueError("Use the p=∞ representative norm for offline fixed budgets")
    if (existing_features is None) != (existing_losses is None):
        raise ValueError("Supply both existing features and existing losses")
    if existing_features is not None:
        existing_features = np.asarray(existing_features, dtype=np.float64)
        existing_losses = np.asarray(existing_losses, dtype=np.float64)
        if (fixed or existing_features.ndim != 2 or not len(existing_features)
                or existing_features.shape[1] != features.shape[1]
                or not np.isfinite(existing_features).all()
                or existing_losses.shape != (len(existing_features),)
                or not np.isfinite(existing_losses).all() or np.any(existing_losses < 0)):
            raise ValueError("Existing representatives require aligned finite features/losses and native_upper mode")
    old_count = 0 if existing_features is None else len(existing_features)
    if group_norm == "1" and not old_count and frac < 1:
        raise ValueError("The p=1 upper bound requires existing representatives for frac < 1")

    target = int(_size_ratio(size, frac))
    strata = tuple(strata) if strata is not None else ("all",) * size
    groups = tuple(redundancy_groups) if redundancy_groups is not None else tuple(range(size))
    if len(strata) != size or len(groups) != size:
        raise ValueError("Strata and redundancy groups must align to features")
    if max_per_group is not None and (type(max_per_group) is not int or max_per_group < 1):
        raise ValueError("Redundancy cap must be a positive integer")
    quotas = _requirements(strata, min_per_stratum)
    if quotas and max_per_group is not None:
        group_stratum = {}
        for group, stratum in zip(groups, strata):
            if group_stratum.setdefault(group, stratum) != stratum:
                raise ValueError("Quota and redundancy groups must be nested within one stratum")
    # Reject mathematically infeasible fixed quotas before any distance calculation.
    _ordered_discrete(range(size), strata, quotas, groups, max_per_group, target, fixed)

    if frac == 1 and not old_count:
        if target != size or (max_per_group is not None and max(Counter(groups).values()) > max_per_group):
            raise ValueError("The requested redundancy cap conflicts with the 100% pass-through")
        return list(range(size)), {
            "method": "tmcoss", "selection_mode": "offline_adapted",
            "budget_mode": "fixed" if fixed else "native_upper", "solver_status": "not_needed_full_pool",
            "optimizer_budget": None, "target_count": size, "selected_count": size, "batch_count": 0,
            "solve_seconds": 0.0, "distance_seconds": 0.0, "elapsed_seconds": perf_counter() - started,
        }

    count = (size + batch_size - 1) // batch_size
    cap = float(target) if fixed else float(_size_ratio(size, frac))
    if not old_count and cap < count:
        raise ValueError("Budget cannot assign all frames in independent batches. Increase batch_size or frac")
    max_rows = (size + count - 1) // count
    estimated_memory = _memory_estimate(max_rows, old_count)
    if estimated_memory > max_memory:
        raise MemoryError(f"TMCOSS estimated batch memory {estimated_memory} exceeds max_memory={max_memory}")
    deadline = started + timeout_seconds

    all_losses = losses if not old_count else np.concatenate((existing_losses, losses))
    positive = all_losses[all_losses > 0]
    scale = float(np.partition(positive, len(positive) // 2)[len(positive) // 2]) if len(positive) else None
    scaled = np.zeros_like(all_losses)
    if scale:
        valid = all_losses > 0
        scaled[valid] = expit(np.log(all_losses[valid]) - math.log(scale))

    permutation = np.random.default_rng(seed).permutation(size)
    mass = np.zeros(size)
    activation = np.zeros(size)
    best_representative = np.empty(size, dtype=np.int64)
    reports = []
    for batch in np.array_split(permutation, count):
        if perf_counter() >= deadline:
            raise TimeoutError("TMCOSS time limit reached before the next distance matrix")
        n = len(batch)
        if old_count or size == count:
            batch_cap = cap * n / size
        else:
            batch_cap = 1 + (cap - count) * (n - 1) / (size - count)
        batch_features = features[batch]
        reps = batch_features if not old_count else np.concatenate((existing_features, batch_features))
        batch_losses = scaled[old_count + batch]
        if old_count:
            batch_losses = np.concatenate((scaled[:old_count], batch_losses))
        distance_start = perf_counter()
        distance, distance_scale = _distances(batch_features, reps, distance_metric)
        distance_seconds = perf_counter() - distance_start
        best, mass[batch], activation[batch], report = _solve_batch(
            distance, batch_losses, batch_cap, old_count, threshold, rho, solver, deadline, group_norm,
        )
        representative_ids = np.concatenate((-1 - np.arange(old_count), batch))
        best_representative[batch] = representative_ids[best]
        reports.append(dict(
            report, distance_scale=distance_scale, distance_seconds=distance_seconds,
            distance_matrix_shape=[n, n + old_count], estimated_memory_upper_bytes=_memory_estimate(n, old_count),
            batch_indices_sha256=sha256(batch.astype("<i8").tobytes()).hexdigest(),
        ))

    threshold_candidates = mass + 1e-8 >= threshold
    tie_order = np.empty(size, dtype=np.int64)
    tie_order[permutation] = np.arange(size)
    rank = np.lexsort((tie_order, -scaled[old_count:], -activation, -mass, ~threshold_candidates))
    discrete = rank[threshold_candidates[rank]]
    candidates = rank if fixed else discrete
    selected = _ordered_discrete(candidates, strata, quotas, groups, max_per_group, target, fixed)
    return selected, {
        "method": "tmcoss",
        "selection_mode": "offline_adapted",
        "budget_mode": "fixed" if fixed else "native_upper",
        "frac": frac,
        "optimizer_budget": cap,
        "optimizer_budget_norm_p": group_norm,
        "target_count": target,
        "threshold_candidate_count": int(len(discrete)),
        "selected_count": len(selected),
        "selected_threshold_candidates": sum(bool(threshold_candidates[index]) for index in selected),
        "budget_rounding": "floor(Decimal(str(frac)) * incoming_count)",
        "solver": solver,
        "solver_status": "optimal",
        "timeout_seconds": timeout_seconds,
        "estimated_memory_upper_bytes": estimated_memory,
        "process_peak_rss_bytes": _process_peak_rss(),
        "process_peak_rss_scope": "entire process since launch",
        "distance_metric": distance_metric,
        "distance_scaling": "maximum within batch; zero matrices stay zero",
        "loss_scaling": "loss/(loss + upper median of positive losses), zero stays zero",
        "positive_loss_scale": scale,
        "rho": rho,
        "threshold": threshold,
        "scenario_quota": quotas,
        "max_per_group": max_per_group,
        "seed": seed,
        "batch_count": count,
        "batch_approximation": count > 1,
        "batches": reports,
        "distance_seconds": sum(batch["distance_seconds"] for batch in reports),
        "solve_seconds": sum(batch["solve_seconds"] for batch in reports),
        "continuous_column_mass": mass.tolist(),
        "continuous_column_norm": activation.tolist(),
        "continuous_assignment_argmax": best_representative.tolist(),
        "existing_assignment_encoding": "negative index -1-j",
        "elapsed_seconds": perf_counter() - started,
    }
