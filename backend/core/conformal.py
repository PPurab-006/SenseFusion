"""Mondrian Conformal Calibration (15 subsets) and Marginal Split-CP baseline."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch

from backend.core.config import ARTIFACTS_DIR, MODALITIES, NUM_CLASSES, NUM_MODALITIES
from backend.core.contracts import SensorStatus
from backend.core.decf_model import DECFNetwork


def all_nonempty_masks(num_modalities: int = NUM_MODALITIES) -> list[tuple[int, ...]]:
    """Return all 2^M - 1 non-empty binary masks in descending popcount order."""
    masks = [
        m for m in product((0, 1), repeat=num_modalities) if sum(m) > 0
    ]
    masks.sort(key=lambda m: (-sum(m), tuple(-b for b in m)))
    return masks


def mask_to_key(mask: Sequence[int]) -> str:
    return "".join(str(int(b)) for b in mask)


def key_to_mask(key: str) -> tuple[int, ...]:
    return tuple(int(ch) for ch in key)


class MondrianConformalCalibrator:
    """Subset-conditional Mondrian Conformal Prediction over all 15 modality masks."""

    def __init__(self, alpha: float = 0.10, lam: float = 0.25) -> None:
        self.alpha = float(alpha)
        self.lam = float(lam)
        self.quantiles: dict[str, float] = {}
        self.is_fitted: bool = False

    def nonconformity_scores(
        self,
        probs: np.ndarray,
        vacuity: np.ndarray,
    ) -> np.ndarray:
        """Compute MCCF Eq. 5 non-conformity r(x, k, s) = 1 - pi_k + lam * u for all k."""
        return 1.0 - probs + self.lam * vacuity[:, None]

    @torch.no_grad()
    def fit(
        self,
        model: DECFNetwork,
        x_cal: np.ndarray,
        y_cal: np.ndarray,
        batch_size: int = 256,
        device: Optional[torch.device] = None,
    ) -> "MondrianConformalCalibrator":
        """Calibrate exact finite-sample quantile q_hat_s for each of the 15 masks."""
        model.eval()
        dev = device or next(model.parameters()).device
        x_tensor = torch.as_tensor(x_cal, dtype=torch.float32, device=dev)
        y_arr = np.asarray(y_cal, dtype=np.int64)
        n_cal = len(y_arr)
        q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - self.alpha))) / float(n_cal))

        self.quantiles = {}
        for mask in all_nonempty_masks(NUM_MODALITIES):
            key = mask_to_key(mask)
            w_mask = torch.tensor(mask, dtype=torch.float32, device=dev).unsqueeze(0)
            scores_list: list[np.ndarray] = []

            for start in range(0, n_cal, batch_size):
                xb = x_tensor[start : start + batch_size]
                wb = w_mask.expand(xb.shape[0], -1)
                xb_masked = torch.where(wb.unsqueeze(-1) > 0, xb, torch.zeros_like(xb))
                out = model(xb_masked, wb)
                probs = out["probs"].detach().cpu().numpy()
                vac = out["vacuity"].detach().cpu().numpy()
                yb = y_arr[start : start + batch_size]
                true_probs = probs[np.arange(len(yb)), yb]
                r_scores = 1.0 - true_probs + self.lam * vac
                scores_list.append(r_scores)

            all_scores = np.concatenate(scores_list, axis=0)
            self.quantiles[key] = float(np.quantile(all_scores, q_level, method="higher"))

        self.is_fitted = True
        return self

    def effective_quantile(
        self,
        mask: Sequence[int],
        weights: Optional[dict[str, float]] = None,
        statuses: Optional[dict[str, SensorStatus]] = None,
    ) -> float:
        """Return quantile for `mask`, conservatively blended if any modality is DEGRADED."""
        if not self.is_fitted:
            raise RuntimeError("MondrianConformalCalibrator must be fitted or loaded first")
        key = mask_to_key(mask)
        if key not in self.quantiles:
            raise ValueError(f"Invalid or empty modality mask: {list(mask)}")

        q_eff = self.quantiles[key]
        if weights is None or statuses is None:
            return q_eff

        for idx, mod in enumerate(MODALITIES):
            if mask[idx] == 1 and statuses.get(mod) == SensorStatus.DEGRADED:
                w_m = float(weights.get(mod, 0.5))
                gamma = float(min(1.0, max(0.0, (0.75 - w_m) / 0.50)))
                sub_mask = list(mask)
                sub_mask[idx] = 0
                if sum(sub_mask) > 0:
                    q_drop = self.quantiles[mask_to_key(sub_mask)]
                    q_blended = (1.0 - gamma) * q_eff + gamma * q_drop
                    q_eff = max(q_eff, q_blended)
        return float(q_eff)

    def predict_set(
        self,
        probs: np.ndarray,
        vacuity: float,
        mask: Sequence[int],
        weights: Optional[dict[str, float]] = None,
        statuses: Optional[dict[str, SensorStatus]] = None,
    ) -> list[int]:
        """Compute conformal prediction set C(x, s) as a sorted non-empty list of class IDs."""
        if sum(mask) == 0:
            return list(range(NUM_CLASSES))

        q_eff = self.effective_quantile(mask, weights=weights, statuses=statuses)
        probs_1d = np.asarray(probs, dtype=np.float64)
        scores = 1.0 - probs_1d + self.lam * float(vacuity)
        cset = [int(k) for k in range(NUM_CLASSES) if scores[k] <= q_eff]
        if not cset:
            cset = [int(np.argmax(probs_1d))]
        return cset

    def predict_sets_batch(
        self,
        probs: np.ndarray,
        vacuities: np.ndarray,
        mask: Sequence[int],
    ) -> list[list[int]]:
        """Vectorized batch prediction sets for a fixed modality mask."""
        if sum(mask) == 0:
            return [list(range(NUM_CLASSES)) for _ in range(len(probs))]
        q_eff = self.effective_quantile(mask)
        scores = self.nonconformity_scores(probs, vacuities)
        included = scores <= q_eff
        sets: list[list[int]] = []
        for i in range(len(probs)):
            row = [int(k) for k in range(NUM_CLASSES) if included[i, k]]
            if not row:
                row = [int(np.argmax(probs[i]))]
            sets.append(row)
        return sets

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "lam": self.lam,
            "quantiles": dict(self.quantiles),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MondrianConformalCalibrator":
        inst = cls(alpha=float(data["alpha"]), lam=float(data["lam"]))
        inst.quantiles = {str(k): float(v) for k, v in data["quantiles"].items()}
        inst.is_fitted = True
        return inst


class MarginalSplitConformalBaseline:
    """Standard split-conformal baseline calibrated ONLY on full-modality [1,1,1,1] inputs."""

    def __init__(self, alpha: float = 0.10) -> None:
        self.alpha = float(alpha)
        self.q_global: float = 1.0
        self.is_fitted: bool = False

    @torch.no_grad()
    def fit(
        self,
        model: DECFNetwork,
        x_cal: np.ndarray,
        y_cal: np.ndarray,
        batch_size: int = 256,
        device: Optional[torch.device] = None,
    ) -> "MarginalSplitConformalBaseline":
        model.eval()
        dev = device or next(model.parameters()).device
        x_tensor = torch.as_tensor(x_cal, dtype=torch.float32, device=dev)
        y_arr = np.asarray(y_cal, dtype=np.int64)
        n_cal = len(y_arr)
        q_level = min(1.0, float(np.ceil((n_cal + 1) * (1.0 - self.alpha))) / float(n_cal))

        full_mask = torch.ones((1, NUM_MODALITIES), dtype=torch.float32, device=dev)
        scores_list: list[np.ndarray] = []
        for start in range(0, n_cal, batch_size):
            xb = x_tensor[start : start + batch_size]
            wb = full_mask.expand(xb.shape[0], -1)
            out = model(xb, wb)
            probs = out["probs"].detach().cpu().numpy()
            yb = y_arr[start : start + batch_size]
            true_probs = probs[np.arange(len(yb)), yb]
            scores_list.append(1.0 - true_probs)

        all_scores = np.concatenate(scores_list, axis=0)
        self.q_global = float(np.quantile(all_scores, q_level, method="higher"))
        self.is_fitted = True
        return self

    def predict_sets_batch(self, probs: np.ndarray) -> list[list[int]]:
        if not self.is_fitted:
            raise RuntimeError("MarginalSplitConformalBaseline must be fitted or loaded first")
        scores = 1.0 - np.asarray(probs, dtype=np.float64)
        included = scores <= self.q_global
        sets: list[list[int]] = []
        for i in range(len(probs)):
            row = [int(k) for k in range(NUM_CLASSES) if included[i, k]]
            if not row:
                row = [int(np.argmax(probs[i]))]
            sets.append(row)
        return sets

    def to_dict(self) -> dict[str, Any]:
        return {
            "alpha": self.alpha,
            "q_global": self.q_global,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "MarginalSplitConformalBaseline":
        inst = cls(alpha=float(data["alpha"]))
        inst.q_global = float(data["q_global"])
        inst.is_fitted = True
        return inst


def save_conformal_artifacts(
    mondrian: MondrianConformalCalibrator,
    marginal_baseline: Optional[MarginalSplitConformalBaseline] = None,
    path: Optional[Path] = None,
) -> Path:
    """Save Mondrian quantiles and Marginal baseline quantile to JSON."""
    out_path = path or (ARTIFACTS_DIR / "conformal_quantiles.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "mondrian": mondrian.to_dict(),
    }
    if marginal_baseline is not None:
        payload["marginal_baseline"] = marginal_baseline.to_dict()
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return out_path


def load_conformal_artifacts(
    path: Optional[Path] = None,
) -> tuple[MondrianConformalCalibrator, Optional[MarginalSplitConformalBaseline]]:
    """Load Mondrian quantiles and optional Marginal baseline from JSON."""
    in_path = path or (ARTIFACTS_DIR / "conformal_quantiles.json")
    data = json.loads(in_path.read_text(encoding="utf-8"))
    mondrian = MondrianConformalCalibrator.from_dict(data["mondrian"])
    marginal = (
        MarginalSplitConformalBaseline.from_dict(data["marginal_baseline"])
        if "marginal_baseline" in data
        else None
    )
    return mondrian, marginal
