"""5-Mode Sensor Health Sentinel with GIML reliability & DUAL-Health separation."""

from __future__ import annotations

import json
from collections import deque
from itertools import combinations
from pathlib import Path
from typing import Any, Iterable, Optional

import numpy as np
from sklearn.linear_model import Ridge

from backend.core.config import (
    ARTIFACTS_DIR,
    DEFAULT_RELIABILITY_DEGRADED_THRESHOLD,
    DEFAULT_RELIABILITY_MISSING_THRESHOLD,
    FEATURES_PER_MODALITY,
    MODALITIES,
    NUM_MODALITIES,
)
from backend.core.contracts import (
    FaultType,
    ModalityHealthReport,
    ModalityName,
    MultiModalFrame,
    SentinelFrameOutput,
    SensorStatus,
)


class SensorHealthSentinel:
    """Evaluates per-modality sensor health across 5 fault modes in real time.

    Incorporates:
    - GIML (2026) continuous reliability weighting w_m(t) in [0, 1]
    - DUAL-Health (2025) input-noise vs. genuine environmental fluctuation separation
    - Subset & pairwise leave-one-out cross-modal consensus isolation (robust under
      multi-sensor failure)
    - Strict oracle isolation: never reads `frame.oracle_clean_features`
    """

    def __init__(
        self,
        window_size: int = 12,
        ridge_alpha: float = 5.0,
        ewma_alpha: float = 0.25,
        missing_threshold: float = DEFAULT_RELIABILITY_MISSING_THRESHOLD,
        degraded_threshold: float = DEFAULT_RELIABILITY_DEGRADED_THRESHOLD,
    ) -> None:
        self.window_size = max(6, window_size)
        self.ridge_alpha = ridge_alpha
        self.ewma_alpha = ewma_alpha
        self.missing_threshold = missing_threshold
        self.degraded_threshold = degraded_threshold

        self.is_calibrated: bool = False

        # Calibration parameters
        self.mean: dict[str, np.ndarray] = {}
        self.std: dict[str, np.ndarray] = {}
        # predictors[target_mod][subset_key] = {"W": (6, 6*|S|), "b": (6,), "Sigma_inv": (6,6), "nis_ref": float}
        self.predictors: dict[str, dict[str, dict[str, Any]]] = {}
        self.delta_rms: dict[str, float] = {}
        self.roughness_rms: dict[str, float] = {}
        self.channel_range_ref: dict[str, float] = {}
        self.ewma_norm_ref: dict[str, float] = {}

        # Rolling per-modality state
        self._history: dict[str, deque[np.ndarray]] = {}
        self._ewma_res: dict[str, np.ndarray] = {}
        self._prev_ewma_res: dict[str, np.ndarray] = {}
        self._frozen_streak: dict[str, int] = {}
        self._drift_streak: dict[str, int] = {}
        self._roughness_ema: dict[str, float] = {}
        self._osc_ema: dict[str, float] = {}
        self._spike_latched: dict[str, bool] = {}
        self._prev_frame_usable: dict[str, bool] = {}
        self.reset()

    def reset(self) -> None:
        """Clear rolling temporal buffers between episodes."""
        self._history = {mod: deque(maxlen=self.window_size) for mod in MODALITIES}
        self._ewma_res = {
            mod: np.zeros(FEATURES_PER_MODALITY, dtype=np.float64) for mod in MODALITIES
        }
        self._prev_ewma_res = {
            mod: np.zeros(FEATURES_PER_MODALITY, dtype=np.float64) for mod in MODALITIES
        }
        self._frozen_streak = {mod: 0 for mod in MODALITIES}
        self._drift_streak = {mod: 0 for mod in MODALITIES}
        self._roughness_ema = {mod: 0.0 for mod in MODALITIES}
        self._osc_ema = {mod: 0.0 for mod in MODALITIES}
        self._spike_latched = {mod: False for mod in MODALITIES}
        self._prev_frame_usable = {mod: False for mod in MODALITIES}

    def clear_modality_fault_memory(self, mod: str) -> None:
        """Reset accumulated EWMA/drift memory for one modality after bias lock-in."""
        self._ewma_res[mod] = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
        self._prev_ewma_res[mod] = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
        self._drift_streak[mod] = 0
        self._spike_latched[mod] = False

    @staticmethod
    def _subset_key(mods: Iterable[str]) -> str:
        return "+".join(sorted(mods))

    def fit(
        self,
        raw_by_modality: dict[str, np.ndarray],
        episode_sequences: Optional[list[dict[str, np.ndarray]]] = None,
        save_path: Optional[Path] = None,
    ) -> "SensorHealthSentinel":
        """Calibrate cross-modal predictors, residual covariances, and temporal baselines.

        Args:
            raw_by_modality: Clean training data dict {mod: (N, 6)} in raw physical units.
            episode_sequences: Optional list of clean sequential episode dicts {mod: (T, 6)}
                for accurate 1st/2nd-order temporal baseline calibration.
            save_path: Optional path to save calibration JSON.
        """
        self.mean = {}
        self.std = {}
        std_data: dict[str, np.ndarray] = {}

        for mod in MODALITIES:
            arr = np.asarray(raw_by_modality[mod], dtype=np.float64)
            if arr.ndim == 3:
                arr = arr.reshape(-1, FEATURES_PER_MODALITY)
            mu = arr.mean(axis=0)
            sd = np.maximum(arr.std(axis=0), 1e-6)
            self.mean[mod] = mu
            self.std[mod] = sd
            std_data[mod] = (arr - mu) / sd
            self.channel_range_ref[mod] = float(np.percentile(np.linalg.norm(std_data[mod], axis=1), 99))

        # Fit Ridge predictors and residual inverse covariances for every non-empty
        # subset of the other 3 modalities (7 subsets per target modality).
        self.predictors = {mod: {} for mod in MODALITIES}
        for target in MODALITIES:
            others = [m for m in MODALITIES if m != target]
            Y = std_data[target]
            for r in (1, 2, 3):
                for subset in combinations(others, r):
                    key = self._subset_key(subset)
                    X = np.hstack([std_data[m] for m in subset])
                    reg = Ridge(alpha=self.ridge_alpha)
                    reg.fit(X, Y)
                    preds = reg.predict(X)
                    res = Y - preds
                    cov = np.cov(res, rowvar=False) + 1e-3 * np.eye(FEATURES_PER_MODALITY)
                    cov_inv = np.linalg.inv(cov)
                    # Vectorized NIS on clean training residuals: diag(res @ cov_inv @ res.T)
                    nis_vals = np.einsum("ni,ij,nj->n", res, cov_inv, res)
                    nis_ref = float(np.percentile(nis_vals, 99.7))

                    self.predictors[target][key] = {
                        "W": reg.coef_.astype(np.float64),        # (6, 6*r)
                        "b": reg.intercept_.astype(np.float64),   # (6,)
                        "Sigma_inv": cov_inv.astype(np.float64),  # (6, 6)
                        "nis_ref": max(nis_ref, 14.0),
                    }

        # Calibrate clean temporal delta and second-order roughness statistics
        seqs: list[dict[str, np.ndarray]] = []
        if episode_sequences:
            for ep in episode_sequences:
                seqs.append(
                    {
                        mod: (np.asarray(ep[mod], dtype=np.float64) - self.mean[mod]) / self.std[mod]
                        for mod in MODALITIES
                    }
                )
        else:
            # Treat std_data as a trajectory (filtering huge episode-boundary jumps via median/percentile)
            seqs.append(std_data)

        for mod in MODALITIES:
            d1_norms = []
            d2_norms = []
            for seq in seqs:
                arr = seq[mod]
                if len(arr) >= 3:
                    d1 = np.linalg.norm(arr[1:] - arr[:-1], axis=1)
                    d2 = np.linalg.norm(arr[2:] - 2.0 * arr[1:-1] + arr[:-2], axis=1)
                    d1_norms.append(d1)
                    d2_norms.append(d2)

            all_d1 = np.concatenate(d1_norms) if d1_norms else np.array([1.0])
            all_d2 = np.concatenate(d2_norms) if d2_norms else np.array([1.0])
            # Use 95th/90th robust scale so occasional sharp regime transitions don't inflate noise floor
            self.delta_rms[mod] = float(max(np.percentile(all_d1, 80), 0.35))
            self.roughness_rms[mod] = float(max(np.percentile(all_d2, 85), 0.45))

            # Clean EWMA norm baseline computed over actual sequential clean trajectories
            full_key = self._subset_key([m for m in MODALITIES if m != mod])
            pred_info = self.predictors[mod][full_key]
            sorted_others = sorted(m for m in MODALITIES if m != mod)
            ep_ewma_norms = []
            for seq in seqs:
                X_seq = np.hstack([seq[m] for m in sorted_others])
                res_seq = seq[mod] - (X_seq @ pred_info["W"].T + pred_info["b"])
                ewma_vec = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
                for row in res_seq:
                    ewma_vec = self.ewma_alpha * row + (1.0 - self.ewma_alpha) * ewma_vec
                    ep_ewma_norms.append(float(np.linalg.norm(ewma_vec)))
            self.ewma_norm_ref[mod] = float(
                max(np.percentile(ep_ewma_norms, 99.0), 1.35)
                if ep_ewma_norms
                else 1.5
            )

        self.is_calibrated = True
        self.reset()

        if save_path is not None:
            self.save(save_path)

        return self

    def save(self, path: Optional[Path] = None) -> Path:
        """Persist Sentinel calibration parameters cleanly to JSON."""
        if not self.is_calibrated:
            raise RuntimeError("Cannot save uncalibrated SensorHealthSentinel")
        out_path = path or (ARTIFACTS_DIR / "sentinel_calibration.json")
        out_path.parent.mkdir(parents=True, exist_ok=True)

        ser_predictors: dict[str, dict[str, dict[str, Any]]] = {}
        for target, subsets in self.predictors.items():
            ser_predictors[target] = {}
            for key, info in subsets.items():
                ser_predictors[target][key] = {
                    "W": info["W"].tolist(),
                    "b": info["b"].tolist(),
                    "Sigma_inv": info["Sigma_inv"].tolist(),
                    "nis_ref": float(info["nis_ref"]),
                }

        payload = {
            "window_size": self.window_size,
            "ridge_alpha": self.ridge_alpha,
            "ewma_alpha": self.ewma_alpha,
            "missing_threshold": self.missing_threshold,
            "degraded_threshold": self.degraded_threshold,
            "mean": {m: self.mean[m].tolist() for m in MODALITIES},
            "std": {m: self.std[m].tolist() for m in MODALITIES},
            "delta_rms": self.delta_rms,
            "roughness_rms": self.roughness_rms,
            "channel_range_ref": self.channel_range_ref,
            "ewma_norm_ref": self.ewma_norm_ref,
            "predictors": ser_predictors,
        }
        out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        return out_path

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "SensorHealthSentinel":
        """Load Sentinel calibration parameters from JSON."""
        in_path = path or (ARTIFACTS_DIR / "sentinel_calibration.json")
        data = json.loads(in_path.read_text(encoding="utf-8"))
        inst = cls(
            window_size=data["window_size"],
            ridge_alpha=data["ridge_alpha"],
            ewma_alpha=data["ewma_alpha"],
            missing_threshold=data["missing_threshold"],
            degraded_threshold=data["degraded_threshold"],
        )
        inst.mean = {m: np.asarray(data["mean"][m], dtype=np.float64) for m in MODALITIES}
        inst.std = {m: np.asarray(data["std"][m], dtype=np.float64) for m in MODALITIES}
        inst.delta_rms = {m: float(data["delta_rms"][m]) for m in MODALITIES}
        inst.roughness_rms = {m: float(data["roughness_rms"][m]) for m in MODALITIES}
        inst.channel_range_ref = {m: float(data["channel_range_ref"][m]) for m in MODALITIES}
        inst.ewma_norm_ref = {m: float(data["ewma_norm_ref"][m]) for m in MODALITIES}
        inst.predictors = {}
        for target, subsets in data["predictors"].items():
            inst.predictors[target] = {}
            for key, info in subsets.items():
                inst.predictors[target][key] = {
                    "W": np.asarray(info["W"], dtype=np.float64),
                    "b": np.asarray(info["b"], dtype=np.float64),
                    "Sigma_inv": np.asarray(info["Sigma_inv"], dtype=np.float64),
                    "nis_ref": float(info["nis_ref"]),
                }
        inst.is_calibrated = True
        inst.reset()
        return inst

    def _predict_subset(
        self,
        target: str,
        subset_mods: list[str],
        x_std: dict[str, np.ndarray],
    ) -> tuple[np.ndarray, float, float]:
        """Return (residual_vec, nis, nis_ref) predicting `target` from `subset_mods`."""
        key = self._subset_key(subset_mods)
        info = self.predictors[target][key]
        x_in = np.concatenate([x_std[m] for m in sorted(subset_mods)])
        pred = info["W"] @ x_in + info["b"]
        res = x_std[target] - pred
        nis = float(res @ info["Sigma_inv"] @ res)
        return res, nis, float(info["nis_ref"])

    def evaluate(self, frame: MultiModalFrame) -> SentinelFrameOutput:
        """Evaluate a single MultiModalFrame (strictly ignoring oracle_clean_features)."""
        if not self.is_calibrated:
            raise RuntimeError("SensorHealthSentinel must be calibrated via fit() or load() first")

        # 1. Extract and standardize present samples; detect immediate dropout
        x_std: dict[str, np.ndarray] = {}
        dropout_scores: dict[str, float] = {}
        frozen_scores: dict[str, float] = {}
        temporal_jump_z: dict[str, float] = {}
        raw_roughness_z: dict[str, float] = {}
        oscillation_z: dict[str, float] = {}
        range_z: dict[str, float] = {}

        for mod in MODALITIES:
            sample = frame.samples[mod]
            if not sample.available or sample.values is None:
                dropout_scores[mod] = 1.0
                frozen_scores[mod] = 0.0
                self._frozen_streak[mod] = 0
                self._drift_streak[mod] = 0
                self._roughness_ema[mod] = 0.0
                self._osc_ema[mod] = 0.0
                self._spike_latched[mod] = False
                self._prev_frame_usable[mod] = False
                continue

            vec = np.asarray(sample.values, dtype=np.float64)
            if not np.all(np.isfinite(vec)):
                dropout_scores[mod] = 1.0
                frozen_scores[mod] = 0.0
                self._frozen_streak[mod] = 0
                self._drift_streak[mod] = 0
                self._roughness_ema[mod] = 0.0
                self._osc_ema[mod] = 0.0
                self._spike_latched[mod] = False
                self._prev_frame_usable[mod] = False
                continue

            dropout_scores[mod] = 0.0
            z_vec = (vec - self.mean[mod]) / self.std[mod]
            x_std[mod] = z_vec

            hist = self._history[mod]

            # 2. Frozen / Stale check
            if len(hist) >= 1 and self._prev_frame_usable[mod]:
                max_step_diff = float(np.max(np.abs(z_vec - hist[-1])))
                if max_step_diff < 1e-4:
                    self._frozen_streak[mod] += 1
                else:
                    self._frozen_streak[mod] = 0
            else:
                self._frozen_streak[mod] = 0

            # Compute sliding-window std over last 4 frames if available
            win_std_frozen = 0.0
            if len(hist) >= 3:
                recent = np.vstack([hist[-3], hist[-2], hist[-1], z_vec])
                mean_ch_std = float(np.mean(np.std(recent, axis=0)))
                if mean_ch_std < 1e-4:
                    win_std_frozen = 1.0

            streak = self._frozen_streak[mod]
            if streak >= 3 or win_std_frozen >= 1.0:
                frozen_scores[mod] = 1.0
            elif streak == 2:
                # 3 consecutive identical frames -> detected cleanly within <= 4 frames
                frozen_scores[mod] = 0.80
            else:
                frozen_scores[mod] = 0.0

            # 3. Temporal jump, 2nd-order roughness, and 2-step sustained oscillation
            if len(hist) >= 1 and self._prev_frame_usable[mod]:
                d1 = float(np.linalg.norm(z_vec - hist[-1]))
                temporal_jump_z[mod] = d1 / self.delta_rms[mod]
            else:
                d1 = 0.0
                temporal_jump_z[mod] = 0.0

            if len(hist) >= 2 and self._prev_frame_usable[mod]:
                d1_prev = float(np.linalg.norm(hist[-1] - hist[-2]))
                d2 = float(np.linalg.norm(z_vec - 2.0 * hist[-1] + hist[-2]))
                r_z = d2 / self.roughness_rms[mod]
                osc_z = min(d1, d1_prev) / self.delta_rms[mod]
            else:
                r_z = 0.0
                osc_z = 0.0
            raw_roughness_z[mod] = r_z
            oscillation_z[mod] = osc_z

            norm_z = float(np.linalg.norm(z_vec))
            range_z[mod] = max(0.0, (norm_z - self.channel_range_ref[mod]) / 1.5)

            hist.append(z_vec)
            self._prev_frame_usable[mod] = True

        # Active non-dropout, non-severely-frozen modalities for cross-modal consensus
        candidate_mods = [
            m
            for m in MODALITIES
            if dropout_scores[m] < 1.0 and frozen_scores[m] < 0.75
        ]

        # 4. Pairwise Leave-One-Out Consensus & DUAL-Health Environmental Spike Guard
        pairwise_nis_ratio: dict[tuple[str, str], float] = {}
        for m in candidate_mods:
            for j in candidate_mods:
                if m == j:
                    continue
                _, nis, nis_ref = self._predict_subset(m, [j], x_std)
                pairwise_nis_ratio[(m, j)] = nis / nis_ref

        # Count mutually agreeing partners & determine if >= 2 modalities jumped consistently
        jumping_mods = [m for m in candidate_mods if temporal_jump_z[m] > 1.85]
        is_env_spike = False
        if len(jumping_mods) >= 2:
            # Check mutual consistency among jumping modalities
            pair_ratios = [
                pairwise_nis_ratio[(m, j)]
                for i, m in enumerate(jumping_mods)
                for j in jumping_mods[i + 1 :]
            ]
            if pair_ratios and float(np.median(pair_ratios)) <= 2.2:
                is_env_spike = True

        # Pairwise support score: for each candidate modality, look at its smallest
        # pairwise NIS ratio against the other candidates (if >= 3 candidates, a single
        # culprit will have high ratio against ALL partners, while healthy sensors have
        # low ratio against their healthy partners!).
        support_nis_ratio: dict[str, float] = {}
        for m in candidate_mods:
            others = [j for j in candidate_mods if j != m]
            if not others:
                support_nis_ratio[m] = 0.0
            elif len(others) == 1:
                j = others[0]
                # Tie-breaker with temporal jump when only 2 modalities remain
                raw_ratio = pairwise_nis_ratio[(m, j)]
                if temporal_jump_z[m] > 1.8 * max(1.0, temporal_jump_z[j]):
                    support_nis_ratio[m] = raw_ratio
                elif temporal_jump_z[j] > 1.8 * max(1.0, temporal_jump_z[m]):
                    support_nis_ratio[m] = 0.5
                else:
                    support_nis_ratio[m] = raw_ratio
            else:
                ratios = sorted(pairwise_nis_ratio[(m, j)] for j in others)
                # Minimum (best agreeing partner) isolates single culprit cleanly
                support_nis_ratio[m] = float(ratios[0])

        # Identify trusted peer set T: candidates that aren't clearly contradicting or noisy
        trusted_peers = [
            m
            for m in candidate_mods
            if support_nis_ratio[m] < 2.2
            and raw_roughness_z[m] < 2.6
            and self._roughness_ema[m] < 2.2
        ]
        if len(trusted_peers) < 2 and len(candidate_mods) >= 2:
            # Fallback to the top 2 lowest-support-ratio modalities
            trusted_peers = sorted(candidate_mods, key=lambda m: support_nis_ratio[m])[:2]

        # 5. Compute SNR, Drift, Contradiction scores & aggregate health reports
        reports: dict[str, ModalityHealthReport] = {}
        weights: dict[str, float] = {}
        mask: list[int] = []

        for mod in MODALITIES:
            d_score = dropout_scores[mod]
            f_score = frozen_scores[mod]

            if d_score >= 1.0:
                scores = {
                    "dropout": 1.0,
                    "frozen": 0.0,
                    "snr": 0.0,
                    "drift": 0.0,
                    "contradiction": 0.0,
                }
                reports[mod] = ModalityHealthReport(
                    modality=ModalityName(mod),
                    status=SensorStatus.MISSING,
                    reliability=0.0,
                    detected_fault=FaultType.HARD_DROPOUT,
                    fault_scores=scores,
                    is_environmental_spike=False,
                    reason="Signal unavailable or non-finite payload",
                )
                weights[mod] = 0.0
                mask.append(0)
                continue

            # Choose trusted evaluation subset S \ {mod}
            peers = [p for p in trusted_peers if p != mod]
            if not peers:
                peers = [p for p in candidate_mods if p != mod]

            if peers:
                res_vec, nis, nis_ref = self._predict_subset(mod, peers, x_std)
                nis_ratio = nis / nis_ref
            else:
                res_vec = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
                nis_ratio = 0.0

            # If a single modality spiked during an env spike, ignore env_spike for it;
            # otherwise suppress transient jump alarms on env spikes.
            isolated_culprit = (
                mod in support_nis_ratio and support_nis_ratio[mod] >= 2.2
            )
            mod_env_spike = bool(is_env_spike and not isolated_culprit)

            # Update roughness & sustained oscillation EMAs (damped on genuine environmental spike)
            eff_r_z = raw_roughness_z[mod] * (0.25 if mod_env_spike else 1.0)
            eff_osc_z = oscillation_z[mod] * (0.25 if mod_env_spike else 1.0)
            self._roughness_ema[mod] = 0.50 * eff_r_z + 0.50 * self._roughness_ema[mod]
            self._osc_ema[mod] = 0.65 * eff_osc_z + 0.35 * self._osc_ema[mod]

            # SNR score: sustained oscillation (separates broadband noise from 1-step jumps)
            # + sustained roughness EMA
            snr_osc_term = max(0.0, (max(eff_osc_z, self._osc_ema[mod]) - 1.75) / 1.35)
            snr_ema_term = max(0.0, (self._roughness_ema[mod] - 1.85) / 1.45)
            roughness_gate = min(1.0, self._osc_ema[mod] / 1.6)
            snr_range_term = max(0.0, range_z[mod] - 0.5) * 0.40 * roughness_gate
            snr_score = float(
                min(1.0, max(0.0, 0.72 * snr_osc_term + 0.42 * snr_ema_term + snr_range_term))
            )

            # Gradual Bias Drift score: EWMA of signed cross-modal residual
            ewma_alpha_eff = 0.06 if mod_env_spike else self.ewma_alpha
            self._prev_ewma_res[mod] = self._ewma_res[mod].copy()
            self._ewma_res[mod] = (
                ewma_alpha_eff * res_vec + (1.0 - ewma_alpha_eff) * self._ewma_res[mod]
            )
            ewma_norm = float(np.linalg.norm(self._ewma_res[mod]))
            prev_norm = float(np.linalg.norm(self._prev_ewma_res[mod]))
            if ewma_norm > 1e-6 and prev_norm > 1e-6:
                cos_align = float(
                    np.dot(self._ewma_res[mod], self._prev_ewma_res[mod])
                    / (ewma_norm * prev_norm)
                )
            else:
                cos_align = 0.0

            drift_ratio = ewma_norm / self.ewma_norm_ref[mod]
            if cos_align > 0.78 and ewma_norm >= 0.90 * prev_norm and drift_ratio > 0.75:
                self._drift_streak[mod] += 1
            else:
                self._drift_streak[mod] = 0

            # Sustained directional EWMA above clean p99 baseline
            if cos_align > 0.78 and drift_ratio > 1.08:
                drift_score = float(min(1.0, (drift_ratio - 1.08) / 1.15))
            else:
                drift_score = 0.0

            # Contradiction score: Mahalanobis NIS gated by pairwise isolation & env-spike guard
            if mod_env_spike:
                contradiction_score = 0.0
            else:
                effective_nis_ratio = (
                    min(nis_ratio, support_nis_ratio[mod] * 1.15)
                    if mod in support_nis_ratio and len(candidate_mods) >= 3
                    else nis_ratio
                )
                contradiction_score = float(
                    min(1.0, max(0.0, (effective_nis_ratio - 2.10) / 2.10))
                )

            # Latch only if fault began with an abrupt jump spike (unlike gradual drift)
            if (
                contradiction_score >= 0.55
                and temporal_jump_z[mod] > 2.2
                and self._drift_streak[mod] <= 1
                and snr_score < 0.50
            ):
                self._spike_latched[mod] = True
            elif contradiction_score < 0.20:
                self._spike_latched[mod] = False

            scores = {
                "dropout": float(d_score),
                "frozen": float(f_score),
                "snr": float(snr_score),
                "drift": float(drift_score),
                "contradiction": float(contradiction_score),
            }

            # Map fault scores to continuous reliability w_m(t) in [0, 1]
            # Notice: keep healthy clean jitter (scores <= 0.15) -> w_m >= 0.85
            severity_penalty = max(
                f_score,
                0.95 * contradiction_score,
                0.90 * snr_score,
                0.85 * drift_score,
            )
            reliability = float(min(1.0, max(0.0, 1.0 - severity_penalty)))

            if reliability < self.missing_threshold:
                status = SensorStatus.MISSING
                mask_bit = 0
            elif reliability < self.degraded_threshold:
                status = SensorStatus.DEGRADED
                mask_bit = 1
            else:
                status = SensorStatus.OBSERVED
                mask_bit = 1

            # Determine dominant fault type with physical disambiguation
            if status == SensorStatus.OBSERVED and severity_penalty < 0.25:
                detected_fault = FaultType.NONE
                reason = (
                    "Genuine multi-modal environmental shift"
                    if mod_env_spike
                    else "Nominal cross-modal and temporal consistency"
                )
            elif f_score >= 0.65:
                detected_fault = FaultType.FROZEN_STALE
                reason = f"Detected FROZEN_STALE (score={f_score:.2f}, w={reliability:.2f})"
            elif snr_score >= 0.50:
                detected_fault = FaultType.SNR_DEGRADED
                reason = f"Detected SNR_DEGRADED (score={snr_score:.2f}, w={reliability:.2f})"
            elif (
                drift_score >= 0.35
                and self._drift_streak[mod] >= 3
                and self._roughness_ema[mod] < 2.2
                and not self._spike_latched[mod]
            ):
                detected_fault = FaultType.BIAS_DRIFT
                reason = f"Detected BIAS_DRIFT (score={drift_score:.2f}, w={reliability:.2f})"
            elif contradiction_score >= 0.35:
                detected_fault = FaultType.CONTRADICTION_SPIKE
                reason = f"Detected CONTRADICTION_SPIKE (score={contradiction_score:.2f}, w={reliability:.2f})"
            else:
                fault_map = {
                    "frozen": FaultType.FROZEN_STALE,
                    "snr": FaultType.SNR_DEGRADED,
                    "drift": FaultType.BIAS_DRIFT,
                    "contradiction": FaultType.CONTRADICTION_SPIKE,
                }
                best_key = max(fault_map.keys(), key=lambda k: scores[k])
                detected_fault = fault_map[best_key]
                reason = f"Detected {detected_fault.value} (score={scores[best_key]:.2f}, w={reliability:.2f})"

            reports[mod] = ModalityHealthReport(
                modality=ModalityName(mod),
                status=status,
                reliability=reliability,
                detected_fault=detected_fault,
                fault_scores=scores,
                is_environmental_spike=mod_env_spike,
                reason=reason,
            )
            weights[mod] = reliability
            mask.append(mask_bit)

        observed_ratio = float(sum(mask) / NUM_MODALITIES)

        return SentinelFrameOutput(
            step=frame.step,
            timestamp_ms=frame.timestamp_ms,
            modality_mask=mask,
            reliability_weights=weights,
            reports=reports,
            observed_ratio=observed_ratio,
        )
