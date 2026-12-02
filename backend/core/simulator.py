"""Physically coupled 4-modality dataset generator and streaming replay simulator."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Iterator, Optional

import numpy as np

from backend.core.config import (
    ARTIFACTS_DIR,
    FEATURES_PER_MODALITY,
    LATENT_DIM,
    MODALITIES,
    NUM_CLASSES,
    PHYSICS_SEED,
    STEP_INTERVAL_MS,
)
from backend.core.contracts import ModalityName, MultiModalFrame, RawModalitySample


def _softplus(x: np.ndarray) -> np.ndarray:
    return np.log1p(np.exp(-np.abs(x))) + np.maximum(x, 0.0)


class CoupledEnvironmentSimulator:
    """Deterministic physically coupled 4-modality simulator.

    All physics parameters (class centroids, regime covariances, non-linear
    cross-modal projection weights, and physical channel offsets/scales) are
    generated once from `PHYSICS_SEED = 42` so train/val/cal/test splits share
    exact physical exchangeability.
    """

    def __init__(self, physics_seed: int = PHYSICS_SEED, rho: float = 0.72) -> None:
        self.physics_seed = physics_seed
        self.rho = rho

        rng = np.random.default_rng(physics_seed)

        # Canonical latent centroids mu_k in R^6 for each of the 5 scene classes:
        # [z0: proximity_intensity, z1: closing_speed, z2: crowd_density,
        #  z3: acoustic_hazard, z4: mechanical_energy, z5: illumination_visibility]
        self.centroids: np.ndarray = np.array(
            [
                [-1.10, -0.95, -0.90, -1.05, -0.90, 1.15],  # 0: SAFE_CLEAR
                [1.15, 1.45, -0.20, 0.25, 0.75, 0.20],     # 1: APPROACHING_VEHICLE
                [0.45, 0.15, 1.55, 0.35, 0.45, -0.15],     # 2: CROWD_CONGESTION
                [1.55, 0.90, 0.25, -0.10, 1.35, -0.85],    # 3: OBSTACLE_IMPACT_RISK
                [0.35, 0.65, 0.40, 1.75, 0.55, -0.10],     # 4: EMERGENCY_SIREN_HAZARD
            ],
            dtype=np.float64,
        )

        # Regime-specific diagonal-plus-low-rank covariance factors Sigma_k^(1/2)
        self.regime_noise_scales: list[np.ndarray] = []
        base_scales = np.array([0.32, 0.34, 0.30, 0.32, 0.30, 0.28], dtype=np.float64)
        for _ in range(NUM_CLASSES):
            pert = rng.uniform(0.88, 1.12, size=(LATENT_DIM, LATENT_DIM))
            mat = np.diag(base_scales) + 0.04 * (pert - 0.5)
            self.regime_noise_scales.append(mat)

        # Fixed cross-modal projection matrices W_m (6x6) and nonlinear weights V_m (6x6)
        # Domain-aligned base couplings plus fixed seed perturbations.
        domain_priors = {
            "vision": np.array(
                [
                    [0.55, 0.80, 0.35, 0.10, 0.25, 0.25],   # optical_flow_mag
                    [0.35, 0.20, 0.85, 0.10, 0.20, 0.35],   # edge_density
                    [-0.15, 0.05, -0.25, 0.05, -0.10, 0.95],  # luminance_mean
                    [0.25, 0.25, 0.20, 0.70, 0.20, -0.35],  # luminance_mod
                    [0.85, 0.80, 0.15, 0.15, 0.45, -0.10],  # loom_rate
                    [0.30, 0.35, 0.80, 0.30, 0.30, 0.15],   # scene_entropy
                ],
                dtype=np.float64,
            ),
            "audio": np.array(
                [
                    [0.35, 0.45, 0.55, 0.80, 0.35, -0.05],  # rms_db
                    [0.30, 0.65, 0.35, 0.35, 0.60, 0.05],   # low_band_energy
                    [0.15, 0.10, 0.90, 0.25, 0.15, 0.05],   # mid_speech_energy
                    [0.20, 0.30, 0.15, 0.95, 0.20, -0.05],  # high_siren_energy
                    [0.25, 0.35, 0.25, 0.80, 0.25, 0.05],   # spectral_centroid
                    [0.20, 0.25, 0.55, 0.70, 0.30, -0.05],  # zero_crossing_rate
                ],
                dtype=np.float64,
            ),
            "vibration_imu": np.array(
                [
                    [0.50, 0.65, 0.20, 0.20, 0.85, -0.10],  # accel_mag
                    [0.65, 0.75, 0.20, 0.15, 0.80, -0.15],  # jerk_norm
                    [0.35, 0.45, 0.60, 0.20, 0.55, -0.05],  # gyro_yaw_rate
                    [0.45, 0.60, 0.25, 0.30, 0.85, -0.05],  # ground_vib_rms
                    [0.25, 0.55, 0.65, 0.15, 0.50, 0.10],   # stride_cadence
                    [0.45, 0.30, 0.25, 0.10, 0.75, -0.25],  # pitch_tilt
                ],
                dtype=np.float64,
            ),
            "proximity_env": np.array(
                [
                    [-0.95, -0.45, -0.35, -0.10, -0.45, 0.15],  # min_range_m (negated z0)
                    [0.65, 0.90, 0.20, 0.20, 0.50, -0.10],      # closing_velocity
                    [0.35, 0.20, 0.85, 0.20, 0.25, 0.05],       # radial_spread
                    [0.25, 0.20, 0.55, 0.15, 0.20, 0.55],       # thermal_ambient_c
                    [0.35, 0.60, 0.15, 0.25, 0.65, -0.15],      # baro_delta
                    [0.25, 0.20, 0.85, 0.35, 0.20, 0.05],       # rf_density
                ],
                dtype=np.float64,
            ),
        }

        self.linear_proj: dict[str, np.ndarray] = {}
        self.nonlinear_proj: dict[str, np.ndarray] = {}
        self.exclusive_proj: dict[str, np.ndarray] = {}
        self.channel_centers: dict[str, np.ndarray] = {
            "vision": np.array([1.8, 0.45, 0.55, 0.18, 0.25, 3.2], dtype=np.float64),
            "audio": np.array([62.0, 0.42, 0.40, 0.22, 1450.0, 0.18], dtype=np.float64),
            "vibration_imu": np.array([9.95, 1.40, 0.35, 0.28, 1.65, 0.08], dtype=np.float64),
            "proximity_env": np.array([8.5, 1.60, 0.45, 23.0, 0.12, 0.38], dtype=np.float64),
        }
        self.channel_scales: dict[str, np.ndarray] = {
            "vision": np.array([0.85, 0.18, 0.20, 0.12, 0.22, 0.75], dtype=np.float64),
            "audio": np.array([9.5, 0.18, 0.18, 0.20, 420.0, 0.07], dtype=np.float64),
            "vibration_imu": np.array([0.85, 0.65, 0.22, 0.15, 0.42, 0.06], dtype=np.float64),
            "proximity_env": np.array([3.2, 1.15, 0.20, 2.1, 0.08, 0.22], dtype=np.float64),
        }

        for mod in MODALITIES:
            jitter = rng.normal(0.0, 0.06, size=(FEATURES_PER_MODALITY, LATENT_DIM))
            w = domain_priors[mod] + jitter
            # Normalize rows to keep shared variance balanced across channels
            row_norms = np.linalg.norm(w, axis=1, keepdims=True)
            self.linear_proj[mod] = w / np.maximum(row_norms, 1e-6)

            v = rng.normal(0.0, 0.28, size=(FEATURES_PER_MODALITY, LATENT_DIM))
            self.nonlinear_proj[mod] = v

            e = rng.normal(0.0, 0.42, size=(FEATURES_PER_MODALITY, 3))
            self.exclusive_proj[mod] = e

        # Modality-exclusive class signatures (per class, 6D)
        # Deliberately stronger on modality-critical classes so dropping a sensor
        # removes real unique signal and increases epistemic vacuity.
        self.exclusive_class_cues: dict[str, np.ndarray] = {}
        for mod in MODALITIES:
            cues = rng.normal(0.0, 0.18, size=(NUM_CLASSES, FEATURES_PER_MODALITY))
            self.exclusive_class_cues[mod] = cues
        # Enhance physically meaningful exclusive signatures:
        # Audio siren harmonic in EMERGENCY_SIREN_HAZARD (class 4)
        self.exclusive_class_cues["audio"][4, 3] += 0.85
        self.exclusive_class_cues["audio"][4, 4] += 0.45
        # Vision loom_rate & luminance_mod in OBSTACLE_IMPACT_RISK (class 3)
        self.exclusive_class_cues["vision"][3, 4] += 0.75
        self.exclusive_class_cues["vision"][3, 3] += 0.50
        # Proximity min_range_m & rf_density in APPROACHING_VEHICLE (1) / CROWD (2)
        self.exclusive_class_cues["proximity_env"][1, 0] -= 0.70
        self.exclusive_class_cues["proximity_env"][2, 5] += 0.70
        # Vibration jerk_norm & ground_vib_rms in OBSTACLE_IMPACT_RISK (3)
        self.exclusive_class_cues["vibration_imu"][3, 1] += 0.70
        self.exclusive_class_cues["vibration_imu"][3, 3] += 0.55

        self._physics_hash = self._compute_physics_hash()

    def _compute_physics_hash(self) -> str:
        h = hashlib.sha256()
        h.update(self.centroids.tobytes())
        for mod in MODALITIES:
            h.update(self.linear_proj[mod].tobytes())
            h.update(self.nonlinear_proj[mod].tobytes())
            h.update(self.exclusive_proj[mod].tobytes())
            h.update(self.exclusive_class_cues[mod].tobytes())
        return h.hexdigest()

    @property
    def physics_hash(self) -> str:
        """SHA-256 hash of all shared physics parameters."""
        return self._physics_hash

    def _shared_physics_map(self, mod: str, z: np.ndarray) -> np.ndarray:
        """Compute f_m(z(t)) ~75-80% of signal variance."""
        lin = self.linear_proj[mod] @ z
        nl = np.tanh(self.nonlinear_proj[mod] @ z)
        # Smooth physical interaction terms
        interact = 0.14 * np.array(
            [
                _softplus(z[0] * z[1]) - 0.7,
                np.tanh(z[1] * z[4]),
                np.tanh(z[2] - 0.5 * z[5]),
                _softplus(z[3] + 0.3 * z[0]) - 0.7,
                np.tanh(z[0] + 0.4 * z[4]),
                np.tanh(0.5 * z[2] + 0.5 * z[3]),
            ],
            dtype=np.float64,
        )
        return 0.90 * lin + 0.25 * nl + interact

    def _exclusive_signal(
        self,
        mod: str,
        label: int,
        t: int,
        exclusive_state: np.ndarray,
    ) -> np.ndarray:
        """Compute u_m(y_t, t) ~15-20% of signal variance."""
        phase = 0.22 * t
        osc = np.array(
            [
                np.sin(phase + (0.7 if mod == "audio" else 0.0)),
                np.cos(0.5 * phase),
                np.sin(1.3 * phase),
            ],
            dtype=np.float64,
        )
        # Combine class-specific signature, smooth modality-exclusive AR state, and oscillation
        u_norm = (
            0.42 * self.exclusive_class_cues[mod][label]
            + 0.48 * (self.exclusive_proj[mod] @ exclusive_state)
            + 0.16 * (self.exclusive_proj[mod] @ osc)
        )
        return u_norm

    def _generate_trajectory(
        self,
        n_steps: int,
        rng: np.random.Generator,
        hold_min: int = 15,
        hold_max: int = 40,
        sharp_switches: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
        """Simulate a single coupled trajectory of length n_steps."""
        labels = np.empty(n_steps, dtype=np.int64)
        latents = np.empty((n_steps, LATENT_DIM), dtype=np.float64)
        raw_by_mod = {
            mod: np.empty((n_steps, FEATURES_PER_MODALITY), dtype=np.float64)
            for mod in MODALITIES
        }

        # Balanced shuffled regime queue guarantees ~20% class coverage while
        # preserving realistic semi-Markov regime holds and split exchangeability.
        regime_queue: list[int] = list(rng.permutation(NUM_CLASSES))

        def _next_class(prev: Optional[int]) -> int:
            nonlocal regime_queue
            if not regime_queue:
                regime_queue = list(rng.permutation(NUM_CLASSES))
                if prev is not None and regime_queue[0] == prev:
                    swap_idx = int(rng.integers(1, NUM_CLASSES))
                    regime_queue[0], regime_queue[swap_idx] = (
                        regime_queue[swap_idx],
                        regime_queue[0],
                    )
            return int(regime_queue.pop(0))

        cur_label = _next_class(None)
        hold_remaining = int(rng.integers(hold_min, hold_max + 1))
        z = self.centroids[cur_label] + rng.normal(0.0, 0.25, size=LATENT_DIM)
        excl_states = {
            mod: rng.normal(0.0, 0.6, size=3) for mod in MODALITIES
        }

        for t in range(n_steps):
            regime_switched = False
            if t > 0:
                if hold_remaining <= 0:
                    cur_label = _next_class(cur_label)
                    hold_remaining = int(rng.integers(hold_min, hold_max + 1))
                    regime_switched = True
                else:
                    hold_remaining -= 1

            labels[t] = cur_label

            # AR(1) momentum with occasional sharp genuine environmental event
            eta = self.regime_noise_scales[cur_label] @ rng.normal(
                0.0, 1.0, size=LATENT_DIM
            )
            if regime_switched and (sharp_switches or rng.random() < 0.25):
                # Sharp genuine scene transition (e.g. sudden obstacle or siren onset)
                z = 0.25 * z + 0.75 * self.centroids[cur_label] + 0.7 * eta
            else:
                z = self.rho * z + (1.0 - self.rho) * self.centroids[cur_label] + 0.45 * eta

            latents[t] = z

            for mod in MODALITIES:
                excl_states[mod] = 0.80 * excl_states[mod] + rng.normal(
                    0.0, 0.50, size=3
                )
                f_val = self._shared_physics_map(mod, z)
                u_val = self._exclusive_signal(mod, cur_label, t, excl_states[mod])
                eps = rng.normal(0.0, 0.16, size=FEATURES_PER_MODALITY)

                # Standardized physical latent expression mapped to realistic sensor units
                norm_vec = f_val + u_val + eps
                raw_vec = self.channel_centers[mod] + self.channel_scales[mod] * norm_vec
                raw_by_mod[mod][t] = raw_vec

        return labels, latents, raw_by_mod

    def _simulate_balanced_split(
        self,
        n_samples: int,
        seq_len: int,
        split_seed: int,
    ) -> dict[str, Any]:
        """Generate n_samples (frames or windows) using independent regime episodes."""
        rng = np.random.default_rng(split_seed)
        if seq_len < 1:
            raise ValueError("seq_len must be >= 1")

        # Simulate continuous episodes of ~400 frames each so multiple full
        # 5-class cycles complete per episode, keeping even val=800 tightly balanced.
        ep_len = max(400, seq_len + 40)
        labels_list: list[np.ndarray] = []
        latents_list: list[np.ndarray] = []
        mods_list: dict[str, list[np.ndarray]] = {mod: [] for mod in MODALITIES}

        total_collected = 0
        while total_collected < n_samples:
            ep_labels, ep_latents, ep_mods = self._generate_trajectory(
                n_steps=ep_len,
                rng=rng,
                hold_min=15,
                hold_max=35,
            )
            if seq_len == 1:
                labels_list.append(ep_labels)
                latents_list.append(ep_latents)
                for mod in MODALITIES:
                    mods_list[mod].append(ep_mods[mod])
                total_collected += ep_len
            else:
                # Non-overlapping or strided windows of length seq_len
                stride = max(1, seq_len // 2)
                for start in range(0, ep_len - seq_len + 1, stride):
                    end = start + seq_len
                    labels_list.append(ep_labels[end - 1 : end])
                    latents_list.append(ep_latents[start:end][None, :, :])
                    for mod in MODALITIES:
                        mods_list[mod].append(ep_mods[mod][start:end][None, :, :])
                    total_collected += 1
                    if total_collected >= n_samples:
                        break

        y = np.concatenate(labels_list, axis=0)[:n_samples]
        latent = np.concatenate(latents_list, axis=0)[:n_samples]
        raw_by_mod = {
            mod: np.concatenate(mods_list[mod], axis=0)[:n_samples]
            for mod in MODALITIES
        }
        return {
            "y": y,
            "latent": latent,
            "raw_by_mod": raw_by_mod,
        }

    def generate_dataset_splits(
        self,
        n_train: int = 4000,
        n_val: int = 800,
        n_cal: int = 1500,
        n_test: int = 1500,
        seq_len: int = 1,
        split_seeds: Optional[dict[str, int]] = None,
        save_stats: bool = True,
        stats_path: Optional[Path] = None,
    ) -> dict[str, Any]:
        """Generate train, val, cal, test splits and fit scaler strictly on train."""
        seeds = split_seeds or {
            "train": 1001,
            "val": 2002,
            "cal": 3003,
            "test": 4004,
        }
        counts = {
            "train": n_train,
            "val": n_val,
            "cal": n_cal,
            "test": n_test,
        }

        raw_splits: dict[str, dict[str, Any]] = {}
        for split_name, n_items in counts.items():
            raw_splits[split_name] = self._simulate_balanced_split(
                n_samples=n_items,
                seq_len=seq_len,
                split_seed=seeds[split_name],
            )

        # Fit per-modality scaler strictly on train split
        scaler_mean: dict[str, np.ndarray] = {}
        scaler_std: dict[str, np.ndarray] = {}
        for mod in MODALITIES:
            train_arr = raw_splits["train"]["raw_by_mod"][mod]
            flat_train = train_arr.reshape(-1, FEATURES_PER_MODALITY)
            mean = flat_train.mean(axis=0)
            std = np.maximum(flat_train.std(axis=0), 1e-6)
            scaler_mean[mod] = mean
            scaler_std[mod] = std

        splits_out: dict[str, Any] = {
            "physics_hash": self.physics_hash,
            "seq_len": seq_len,
            "split_seeds": seeds,
            "scaler": {
                "mean": {mod: scaler_mean[mod].tolist() for mod in MODALITIES},
                "std": {mod: scaler_std[mod].tolist() for mod in MODALITIES},
            },
        }

        for split_name, data in raw_splits.items():
            x_std_by_mod: dict[str, np.ndarray] = {}
            x_raw_by_mod: dict[str, np.ndarray] = {}
            for mod in MODALITIES:
                arr = data["raw_by_mod"][mod]
                x_raw_by_mod[mod] = arr
                x_std_by_mod[mod] = (arr - scaler_mean[mod]) / scaler_std[mod]

            concat_axis = -1
            x_std = np.concatenate([x_std_by_mod[m] for m in MODALITIES], axis=concat_axis)
            x_raw = np.concatenate([x_raw_by_mod[m] for m in MODALITIES], axis=concat_axis)

            splits_out[split_name] = {
                "X": x_std,
                "X_by_modality": x_std_by_mod,
                "X_raw": x_raw,
                "X_raw_by_modality": x_raw_by_mod,
                "y": data["y"],
                "latent": data["latent"],
                "physics_hash": self.physics_hash,
            }

        if save_stats:
            out_path = stats_path or (ARTIFACTS_DIR / "dataset_stats.json")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            payload = {
                "physics_seed": self.physics_seed,
                "physics_hash": self.physics_hash,
                "rho": self.rho,
                "modalities": list(MODALITIES),
                "mean": splits_out["scaler"]["mean"],
                "std": splits_out["scaler"]["std"],
                "n_train": n_train,
                "n_val": n_val,
                "n_cal": n_cal,
                "n_test": n_test,
                "seq_len": seq_len,
            }
            out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

        return splits_out

    def stream_episode(
        self,
        length: int = 300,
        seed: int = 101,
        scenario_name: str = "default",
    ) -> Iterator[MultiModalFrame]:
        """Yield sequential MultiModalFrame objects at 10 Hz (100 ms steps)."""
        rng = np.random.default_rng(seed)

        if scenario_name == "sharp_switches":
            # Frequent sharp regime transitions (>=15 switches in 500 frames)
            hold_min, hold_max = 18, 28
            sharp = True
        elif scenario_name == "steady_cruise":
            hold_min, hold_max = 30, 45
            sharp = False
        else:
            hold_min, hold_max = 20, 38
            sharp = False

        labels, latents, raw_by_mod = self._generate_trajectory(
            n_steps=length,
            rng=rng,
            hold_min=hold_min,
            hold_max=hold_max,
            sharp_switches=sharp,
        )

        for step in range(length):
            timestamp_ms = step * STEP_INTERVAL_MS
            oracle_clean = {
                mod: [float(v) for v in raw_by_mod[mod][step]]
                for mod in MODALITIES
            }
            samples = {
                mod: RawModalitySample(
                    modality=ModalityName(mod),
                    values=list(oracle_clean[mod]),
                    timestamp_ms=timestamp_ms,
                    available=True,
                )
                for mod in MODALITIES
            }
            yield MultiModalFrame(
                step=step,
                timestamp_ms=timestamp_ms,
                true_label=int(labels[step]),
                true_latent_state=[float(v) for v in latents[step]],
                oracle_clean_features=oracle_clean,
                samples=samples,
            )
