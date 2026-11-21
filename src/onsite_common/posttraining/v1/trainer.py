"""One cached masked imitation trainer for manifest-bound native scopes."""
from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict

import torch

from .artifacts import write_json
from .contracts import TrainingData
from .losses import masked_squared_error, weighted_mean
from ...configuration.training import validate_route_weights


class CachedTrainer:
    """Fit the adapter-selected native scope against cached six-point targets.

    The active contract intentionally has one phase with a fixed imitation
    budget. The checked-in default is 200 epochs; short fixed budgets are
    allowed only through an explicit experiment override. Categorical objectives
    are not part of this trainer; any extra phase request
    fails explicitly instead of silently running an obsolete path.
    """

    def __init__(self, model, data: TrainingData, config, output: Path, device: str):
        data.validate()
        self.model = model.to(device)
        self.training_scope = getattr(model, "training_scope", "regression")
        values = data.features
        if self.training_scope != "regression":
            if data.boundary_features is None:
                raise ValueError("expanded training scope requires manifest-bound native boundary features")
            values = data.boundary_features
        self.x = torch.from_numpy(values).float().to(device)
        self.dropout_mode = getattr(model, "dropout_mode", "eval")
        if self.dropout_mode != "eval":
            raise ValueError("cached training requires eval dropout semantics")
        self.model.eval()
        self.trainable_parameters = [p for p in self.model.parameters() if p.requires_grad]
        if not self.trainable_parameters:
            raise ValueError("native scope has no trainable parameters")
        self.y = torch.from_numpy(data.targets).float().to(device)
        self.mask = torch.from_numpy(data.masks).to(device)
        self.current_mask = torch.from_numpy(data.current_mask).to(device)
        self.config = config
        self.output = output
        self.device = device
        self.steps = 0
        self.started = time.monotonic()
        self.route_ids = data.route_ids
        known_routes = sorted(set(data.route_ids.tolist())) if data.route_ids is not None else []
        self.route_weights = validate_route_weights(config.imitation.get("route_weights", {}), known_routes)
        self.effective_route_weights = {route: self.route_weights.get(route, 1.0) for route in known_routes}
        weights = ([self.effective_route_weights[route] for route in data.route_ids.tolist()]
                   if data.route_ids is not None else [1.0] * len(data.features))
        self.sample_weights = torch.tensor(weights, dtype=torch.float64, device=device)
        self.route_rows = {route: torch.tensor(data.route_ids == route, device=device)
                           for route in known_routes}
        # M0 retention is explicit data, never inferred from a self-prediction.
        # Old takeover-only fixtures remain readable with an all-false mask.
        if data.anchor_targets is not None:
            self.anchor_targets = torch.from_numpy(data.anchor_targets).float().to(device)
        else:
            self.anchor_targets = None
        if data.anchor_mask is not None:
            self.anchor_mask = torch.from_numpy(data.anchor_mask).to(device)
        else:
            self.anchor_mask = torch.zeros(len(data.features), dtype=torch.bool, device=device)
        # M0 rows are retention-only. They must not also be counted as Teacher
        # imitation targets in the ordinary regression objective.
        self.imitation_mask = self.mask & ~self.anchor_mask[:, None]
        # Freeze the source model outputs once at fit start. This is a
        # deterministic proximal/output-distillation reference, not a
        # probability-space KL term; the UniAD regression branch has no logits.
        with torch.no_grad():
            self.m0_reference = self._prediction(self.model, self._all_indices()).detach()

    def _all_indices(self):
        return torch.arange(len(self.x), device=self.device)

    def _prediction(self, model, indices):
        increments = model(self.x[indices]).reshape(-1, self.y.shape[1], 2)
        return increments.cumsum(dim=1)

    @staticmethod
    def _masked_loss(prediction, target, mask):
        """Per-sample loss with zero for rows intentionally lacking that role."""
        output = prediction.new_zeros(len(prediction))
        valid = mask.any(dim=1)
        if valid.any():
            output[valid] = masked_squared_error(
                prediction[valid], target[valid], mask[valid])
        return output

    def _m0_output_distill_loss(self, prediction, indices):
        """Return deterministic source-output proximity loss per cached row."""
        return self._masked_loss(prediction, self.m0_reference[indices], self.mask[indices])

    def _anchor_loss(self, prediction, indices):
        """Return retention loss only for explicit M0 anchor rows."""
        selected = self.anchor_mask[indices]
        if not selected.any():
            return prediction.new_zeros(len(indices))
        if self.anchor_targets is None:
            raise ValueError("anchor rows require explicit M0 targets")
        anchor = masked_squared_error(
            prediction[selected], self.anchor_targets[indices][selected], self.mask[indices][selected])
        output = prediction.new_zeros(len(indices))
        output[selected] = anchor
        return output

    def evaluate(self, indices=None) -> Dict[str, Any]:
        if indices is None:
            indices = self._all_indices()
        self.model.eval()
        with torch.no_grad():
            pred = self._prediction(self.model, indices)
            target, mask = self.y[indices], self.mask[indices]
            per_frame = self._masked_loss(pred, target, mask)
            imitation = self._masked_loss(pred, target, self.imitation_mask[indices])
            distances = (pred - target).norm(dim=-1)
            teacher_rows = self.imitation_mask[indices].any(dim=1)
            weighted_imitation = (weighted_mean(imitation[teacher_rows], self.sample_weights[indices][teacher_rows])
                                  if teacher_rows.any() else pred.new_zeros(()))
            if not torch.isfinite(per_frame).all() or not torch.isfinite(imitation).all():
                raise FloatingPointError("nonfinite full-dataset error")
            metrics = {
                "mse_xy": float(per_frame.mean()),
                "weighted_imitation_mse_xy": float(weighted_imitation),
                "imitation_mse_xy": float(imitation[self.imitation_mask[indices].any(dim=1)].mean())
                if self.imitation_mask[indices].any(dim=1).any() else 0.0,
                "anchor_sample_count": int(self.anchor_mask[indices].sum()),
                "teacher_sample_count": int(self.imitation_mask[indices].any(dim=1).sum()),
                "ade_m": float(distances[mask].mean()),
                "ade_by_horizon_m": [float(distances[mask[:, t], t].mean())
                                     if mask[:, t].any() else None for t in range(mask.shape[1])],
                "valid_points_by_horizon": mask.sum(dim=0).tolist(),
                "anchor_mse_xy": float(self._anchor_loss(pred, indices)[self.anchor_mask[indices]].mean()) if self.anchor_mask[indices].any() else 0.0,
                "m0_output_distill_mse": float(self._m0_output_distill_loss(pred, indices).mean()) if len(indices) else 0.0,
            }
            metrics["by_route"] = {}
            for route, rows in self.route_rows.items():
                selected = rows[indices]
                if not selected.any():
                    continue
                teacher = selected & teacher_rows
                metrics["by_route"][route] = {
                    "sample_count": int(selected.sum()),
                    "teacher_sample_count": int(teacher.sum()),
                    "anchor_sample_count": int((selected & self.anchor_mask[indices]).sum()),
                    "mse_xy": float(per_frame[selected].mean()),
                    "imitation_mse_xy": float(imitation[teacher].mean()) if teacher.any() else 0.0,
                    "ade_m": float(distances[selected][mask[selected]].mean()),
                }
        return metrics

    def _objective(self, metrics):
        return (metrics["weighted_imitation_mse_xy"]
                + self.config.optimizer["m0_anchor_weight"] * metrics["anchor_mse_xy"]
                + self.config.optimizer["m0_output_distill_weight"] * metrics["m0_output_distill_mse"])

    def fit_phase(self, phase: str = "imitation"):
        if phase != "imitation":
            raise ValueError("cached native trainer supports only imitation")
        settings = self.config.imitation
        if settings["min_epochs"] != settings["max_epochs"]:
            raise ValueError("cached native trainer requires a fixed epoch budget")
        all_indices = self._all_indices()
        indices = all_indices
        optimizer = torch.optim.AdamW(
            self.trainable_parameters, lr=settings["learning_rate"],
            weight_decay=self.config.optimizer["weight_decay"],
            betas=tuple(self.config.optimizer["betas"]), eps=self.config.optimizer["eps"])
        initial = self.evaluate(indices)
        best = self._objective(initial)
        best_state = copy.deepcopy(self.model.state_dict())
        best_epoch, completed = 0, 0
        stop_reason = "maximum_epochs_reached"
        log_path = self.output / "epochs.jsonl"
        self.output.mkdir(parents=True, exist_ok=True)
        # A fixed-budget fit is deliberate. Even a zero initial objective is
        # logged and evaluated through the full budget for reproducible runs.
        for epoch in range(1, settings["max_epochs"] + 1):
            started = time.monotonic()
            order = indices[torch.randperm(len(indices), device=self.device)]
            self.model.eval()  # Keep native dropout disabled, with gradients enabled.
            loss_sum, grad_max = 0.0, 0.0
            for chunk in order.split(self.config.optimizer["batch_size"]):
                optimizer.zero_grad(set_to_none=True)
                prediction = self._prediction(self.model, chunk)
                losses = self._masked_loss(prediction, self.y[chunk], self.imitation_mask[chunk])
                anchors = self._anchor_loss(prediction, chunk)
                proximal = self._m0_output_distill_loss(prediction, chunk)
                teacher_rows = self.imitation_mask[chunk].any(dim=1)
                anchor_rows = self.anchor_mask[chunk]
                proximal_rows = self.mask[chunk].any(dim=1)
                terms = []
                if teacher_rows.any():
                    terms.append(weighted_mean(losses[teacher_rows], self.sample_weights[chunk][teacher_rows]))
                if anchor_rows.any():
                    terms.append(self.config.optimizer["m0_anchor_weight"] * anchors[anchor_rows].mean())
                if (self.config.optimizer["m0_output_distill_weight"] > 0
                        and proximal_rows.any()):
                    terms.append(self.config.optimizer["m0_output_distill_weight"]
                                 * proximal[proximal_rows].mean())
                loss = sum(terms) if terms else prediction.sum() * 0.0
                if not torch.isfinite(loss):
                    raise FloatingPointError("nonfinite imitation loss")
                if loss.requires_grad:
                    loss.backward()
                    gradients = [p.grad for p in self.trainable_parameters]
                    if any(g is None or not torch.isfinite(g).all() for g in gradients):
                        raise FloatingPointError("missing or nonfinite native scope gradient")
                    norm = torch.nn.utils.clip_grad_norm_(
                        self.trainable_parameters, self.config.optimizer["gradient_clip_norm"])
                    if not math.isfinite(float(norm)):
                        raise FloatingPointError("nonfinite gradient norm")
                    optimizer.step()
                    self.steps += 1
                    grad_max = max(grad_max, float(norm))
                else:
                    norm = 0.0
                loss_sum += float(loss) * len(chunk)
            metrics = self.evaluate(indices)
            objective = self._objective(metrics)
            if objective < best:
                best, best_epoch = objective, epoch
                best_state = copy.deepcopy(self.model.state_dict())
            completed = epoch
            record = {
                "phase": "imitation", "epoch": epoch, "optimizer_steps": self.steps,
                "batch_loss": loss_sum / len(indices), "gradient_norm_max": grad_max,
                "objective": objective, "learning_rate": settings["learning_rate"],
                "epoch_seconds": time.monotonic() - started, "samples": len(indices),
                "full_dataset": self.evaluate(), **metrics}
            with log_path.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps(record, sort_keys=True) + "\n")
            write_json(self.output / "progress.json", {
                "status": "RUNNING", "pid": os.getpid(), "phase": "imitation",
                "epoch": epoch, "epochs": settings["max_epochs"], "completed_steps": self.steps,
                "last_loss": record["batch_loss"], "metrics": metrics,
                "objective": objective, "learning_rate": settings["learning_rate"],
                "elapsed_seconds": time.monotonic() - self.started}, overwrite=True)
            if epoch == 1 or epoch % 25 == 0:
                print(json.dumps(record, sort_keys=True), flush=True)
        if completed == settings["max_epochs"]:
            stop_reason = "fixed_epoch_budget_completed"
        self.model.load_state_dict(best_state, strict=True)
        final = self.evaluate(indices)
        result = {
            "initial": initial, "best": final, "best_epoch": best_epoch,
            "epochs": completed, "max_epochs": settings["max_epochs"], "samples": len(indices),
            "optimizer_steps": self.steps, "elapsed_seconds": time.monotonic() - self.started,
            "objective_name": "weighted_masked_imitation_mse" if self.route_weights else "masked_imitation_mse",
            "route_weights": dict(self.route_weights),
            "effective_route_weights": dict(self.effective_route_weights),
            "best_objective": best,
            "completed": stop_reason != "maximum_epochs_reached",
            "converged": False,
            "stop_reason": stop_reason, "learning_rate_reductions": [],
            "training_scope": self.training_scope,
            "dropout_mode": self.dropout_mode,
            "training_phases": ["imitation"],
        }
        return {k: v.detach().cpu().clone() for k, v in best_state.items()}, result
