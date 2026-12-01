"""Deterministic representative and baseline selection on standardized features."""

import numpy as np


def features(state, target, mask):
    """Use observed ego dynamics and the geometry of the valid native target."""
    names = ["speed_mps", "acceleration_norm_mps2", "angular_velocity_norm_native",
             "final_right_m", "final_forward_m", "path_length_m", "valid_horizons"]
    geometry = []
    for trajectory, valid in zip(target, mask):
        points = trajectory[valid]
        length = np.linalg.norm(np.diff(np.vstack(([0, 0], points)), axis=0), axis=1).sum()
        geometry.append([*points[-1], length, len(points)])
    matrix = np.column_stack((state, geometry))
    columns, stats = [], {}
    for name, values in zip(names, matrix.T):
        observed = np.isfinite(values)
        stat = {"missing_fraction": float(1 - observed.mean())}
        stats[name] = stat
        if not observed.any():
            stat["policy"] = "drop_all_missing"
            continue
        center, scale = float(values[observed].mean()), float(values[observed].std())
        stat.update(mean=center, std=scale, policy="observed_zscore_with_missing_indicator")
        if scale > 0:
            columns.append(np.where(observed, (values - center) / scale, 0.0))
        if not observed.all():
            columns.append(~observed)
    if not columns:
        columns.append(np.zeros(len(state)))  # all observations are identical
    return np.asarray(np.column_stack(columns), dtype=np.float64), stats


def allocate(labels, budget, minimum):
    groups = {}
    for i, label in enumerate(labels):
        groups.setdefault(label, []).append(i)
    if budget < sum(min(minimum, len(indices)) for indices in groups.values()):
        raise ValueError("scenario quota exceeds available budget")
    count = {key: min(minimum, len(indices)) for key, indices in groups.items()}
    remaining = budget - sum(count.values())
    capacity = {key: len(indices) - count[key] for key, indices in groups.items()}
    total = sum(capacity.values())
    if remaining:
        ideal = {key: remaining * capacity[key] / total for key in groups}
        for key in groups:
            count[key] += int(ideal[key])
        order = sorted(groups, key=lambda key: (-(ideal[key] % 1), key))
        for key in order[:budget - sum(count.values())]:
            count[key] += 1
    return [(np.asarray(groups[key]), count[key]) for key in sorted(groups)]


def farthest_first(matrix, budget, rng, metric):
    if budget == 0:
        return []
    if budget == len(matrix):
        return list(range(budget))
    if metric == "cosine":
        if not np.all(np.linalg.norm(matrix, axis=1) > 0):
            raise ValueError("cosine distance requires nonzero feature vectors")
        matrix = matrix / np.linalg.norm(matrix, axis=1, keepdims=True)
    nearest = np.full(len(matrix), np.inf)
    selected = []
    current = int(rng.integers(len(matrix)))
    for _ in range(budget):
        selected.append(current)
        delta = matrix - matrix[current]
        distance = np.einsum("ij,ij->i", delta, delta)
        np.minimum(nearest, distance, out=nearest)
        nearest[current] = -np.inf
        current = int(np.argmax(nearest))
    return selected


def baseline(method, matrix, loss, labels, budget, seed, minimum, metric):
    rng = np.random.default_rng(seed)
    chosen = []
    # The loss-only comparator has no representativeness criterion. An explicit
    # configured quota, when present, applies equally to every comparator.
    if method == "loss" and not minimum:
        return sorted(np.argsort(-loss, kind="stable")[:budget].tolist())
    for indices, count in allocate(labels, budget, minimum):
        if method == "random":
            positions = rng.choice(len(indices), size=count, replace=False)
        elif method == "loss":
            positions = np.argsort(-loss[indices], kind="stable")[:count]
        elif method == "diversity":
            positions = farthest_first(matrix[indices], count, rng, metric)
        else:
            raise ValueError("unknown selection method: " + method)
        chosen.extend(indices[positions].tolist())
    return sorted(chosen)
