"""Thread-safe interactive and scripted fault injector for Gazebo Jetty sensor streams."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

from sim.gazebo_bridge.features import MODALITIES, load_dataset_stats


@dataclass
class FaultApplyResult:
    """Payload ready for SenseFusion POST /api/live/ingest."""

    vision: Optional[list[float]]
    audio: Optional[list[float]]
    vibration_imu: Optional[list[float]]
    proximity_env: Optional[list[float]]
    camera_occluded_hint: bool
    active_faults: dict[str, str]


class BridgeFaultInjector:
    """Thread-safe chaos fault injector mirroring SenseFusion's Chaos Control Deck."""

    KEY_MAP: dict[str, str] = {
        "1": "Vision Blackout (AI-Inferred)",
        "2": "IMU Freeze (FROZEN_STALE)",
        "3": "IMU Broadband Noise (SNR_DEGRADED)",
        "4": "Vision Recover +1.5σ Bias (3-Stage Handshake)",
        "5": "Proximity/Lidar Dropout",
        "6": "Rotor Audio Mute (HARD_DROPOUT)",
        "0": "Recover All Clean",
    }

    def __init__(self, seed: int = 777, stats_path: Optional[Path] = None) -> None:
        self._lock = threading.Lock()
        self._rng = np.random.default_rng(seed)
        _, self._sim_std = load_dataset_stats(stats_path)
        self._tick = 0

        self._vision_blackout = False
        self._vision_bias_sigma = 0.0
        self._imu_freeze = False
        self._imu_noise = False
        self._imu_frozen_vec: Optional[list[float]] = None
        self._prox_dropout = False
        self._prox_noise = False
        self._audio_mute = False

    def apply_key(self, key: str) -> str:
        """Apply single-key fault command ('0'..'6'). Returns human-readable confirmation."""
        k = key.strip()
        with self._lock:
            if k == "1":
                self._vision_blackout = True
                self._vision_bias_sigma = 0.0
                return "[FAULT] 1 -> Vision Blackout ON (dark/flat camera -> AI-INFERRED)"
            if k == "2":
                self._imu_freeze = True
                self._imu_noise = False
                self._imu_frozen_vec = None
                return "[FAULT] 2 -> IMU Freeze ON (latching stale vector -> FROZEN_STALE)"
            if k == "3":
                self._imu_noise = True
                self._imu_freeze = False
                return "[FAULT] 3 -> IMU Broadband Noise ON (vibration spike -> SNR_DEGRADED)"
            if k == "4":
                self._vision_blackout = False
                self._vision_bias_sigma = 1.5
                return "[RECOVER] 4 -> Vision Restored with +1.5σ Bias (3-Stage Handshake)"
            if k == "5":
                self._prox_dropout = True
                self._prox_noise = False
                return "[FAULT] 5 -> Proximity/Lidar Dropout ON"
            if k == "6":
                self._audio_mute = True
                return "[FAULT] 6 -> Rotor Audio Mute ON (audio=None -> HARD_DROPOUT)"
            if k == "0":
                self._reset_locked()
                return "[RECOVER] 0 -> All Sensors Restored Clean"
        return f"[IGNORED] Unknown fault key: {k!r}"

    def _reset_locked(self) -> None:
        self._vision_blackout = False
        self._vision_bias_sigma = 0.0
        self._imu_freeze = False
        self._imu_noise = False
        self._imu_frozen_vec = None
        self._prox_dropout = False
        self._prox_noise = False
        self._audio_mute = False

    def clear_all(self) -> None:
        with self._lock:
            self._reset_locked()

    def set_scripted_time(self, elapsed_s: float) -> Optional[str]:
        """Advance repeatable 45s demo choreography:
        0-10s  : healthy flight
        10-22s : Vision Blackout + Lidar Noise
        22-34s : Vision Recover +1.5s bias + Lidar clean
        34-45s : full healthy recovery
        """
        phase_t = float(elapsed_s) % 45.0
        with self._lock:
            if phase_t < 10.0:
                changed = (
                    self._vision_blackout
                    or self._prox_noise
                    or self._prox_dropout
                    or self._imu_freeze
                    or self._imu_noise
                    or self._audio_mute
                    or self._vision_bias_sigma != 0.0
                )
                self._reset_locked()
                return "SCRIPT [0-10s]: Healthy Gazebo patrol" if changed else None
            if phase_t < 22.0:
                changed = not (self._vision_blackout and self._prox_noise)
                self._reset_locked()
                self._vision_blackout = True
                self._prox_noise = True
                return "SCRIPT [10-22s]: Vision Blackout + Lidar Broadband Noise" if changed else None
            if phase_t < 34.0:
                changed = self._vision_blackout or self._prox_noise or self._vision_bias_sigma != 1.5
                self._reset_locked()
                self._vision_bias_sigma = 1.5
                return "SCRIPT [22-34s]: Vision Recover +1.5σ Bias (3-Stage Handshake)" if changed else None
            changed = self._vision_bias_sigma != 0.0 or self._vision_blackout or self._prox_noise
            self._reset_locked()
            return "SCRIPT [34-45s]: Full Clean Recovery" if changed else None

    def active_faults_summary(self) -> dict[str, str]:
        with self._lock:
            summary: dict[str, str] = {}
            if self._vision_blackout:
                summary["vision"] = "BLACKOUT"
            elif abs(self._vision_bias_sigma) > 1e-6:
                summary["vision"] = f"RECOVER_BIAS_{self._vision_bias_sigma:+.1f}s"
            if self._imu_freeze:
                summary["vibration_imu"] = "FROZEN_STALE"
            elif self._imu_noise:
                summary["vibration_imu"] = "SNR_DEGRADED"
            if self._prox_dropout:
                summary["proximity_env"] = "DROPOUT"
            elif self._prox_noise:
                summary["proximity_env"] = "LIDAR_NOISE"
            if self._audio_mute:
                summary["audio"] = "MUTED"
            return summary

    def apply(self, scaled_vectors: dict[str, list[float]], raw_blackout: bool = False) -> FaultApplyResult:
        """Apply active faults to scaled 4x6D Gazebo vectors before POST /api/live/ingest."""
        with self._lock:
            self._tick += 1
            t = self._tick
            sign = 1.0 if (t % 2 == 0) else -1.0

            vis: Optional[list[float]] = list(scaled_vectors["vision"])
            aud: Optional[list[float]] = list(scaled_vectors["audio"])
            imu: Optional[list[float]] = list(scaled_vectors["vibration_imu"])
            prox: Optional[list[float]] = list(scaled_vectors["proximity_env"])
            occ_hint = bool(raw_blackout)

            # 1 / 4: Vision blackout or biased recovery
            if self._vision_blackout or raw_blackout:
                vis = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                occ_hint = True
            elif abs(self._vision_bias_sigma) > 1e-6 and vis is not None:
                v_arr = np.asarray(vis, dtype=np.float64) + self._vision_bias_sigma * self._sim_std["vision"]
                vis = [float(x) for x in v_arr]

            # 2 / 3: IMU freeze or broadband vibration noise
            if self._imu_freeze and imu is not None:
                if self._imu_frozen_vec is None:
                    self._imu_frozen_vec = list(imu)
                imu = list(self._imu_frozen_vec)
            else:
                self._imu_frozen_vec = None
                if self._imu_noise and imu is not None:
                    i_arr = (
                        np.asarray(imu, dtype=np.float64)
                        + sign * 3.4 * self._sim_std["vibration_imu"]
                        + self._rng.normal(0.0, 1.5, size=6) * self._sim_std["vibration_imu"]
                    )
                    imu = [float(x) for x in i_arr]

            # 5 / scripted: Proximity/Lidar dropout (frozen zero vector -> Sentinel catches FROZEN_STALE/MISSING) or broadband noise
            if self._prox_dropout:
                prox = [0.0, 0.0, 0.0, 24.0, 0.0, 0.0]
            elif self._prox_noise and prox is not None:
                p_arr = (
                    np.asarray(prox, dtype=np.float64)
                    + sign * 3.4 * self._sim_std["proximity_env"]
                    + self._rng.normal(0.0, 1.5, size=6) * self._sim_std["proximity_env"]
                )
                prox = [float(x) for x in p_arr]

            # 6: Rotor Audio mute (audio=None -> Sentinel catches HARD_DROPOUT)
            if self._audio_mute:
                aud = None

            summary = {}
            if occ_hint:
                summary["vision"] = "BLACKOUT"
            elif abs(self._vision_bias_sigma) > 1e-6:
                summary["vision"] = f"RECOVER_BIAS_{self._vision_bias_sigma:+.1f}s"
            if self._imu_freeze:
                summary["vibration_imu"] = "FROZEN_STALE"
            elif self._imu_noise:
                summary["vibration_imu"] = "SNR_DEGRADED"
            if self._prox_dropout:
                summary["proximity_env"] = "DROPOUT"
            elif self._prox_noise:
                summary["proximity_env"] = "LIDAR_NOISE"
            if self._audio_mute:
                summary["audio"] = "MUTED"

            return FaultApplyResult(
                vision=vis,
                audio=aud,
                vibration_imu=imu,
                proximity_env=prox,
                camera_occluded_hint=occ_hint,
                active_faults=summary,
            )

    def to_payload(
        self,
        result: FaultApplyResult,
        timestamp_ms: int,
        source_id: Optional[str] = "gazebo_x500",
        source_label: Optional[str] = "GAZEBO X500 (ROS 2)",
        modality_origins: Optional[dict[str, str]] = None,
        passthrough_raw: bool = False,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "vision": result.vision,
            "audio": result.audio,
            "vibration_imu": result.vibration_imu,
            "proximity_env": result.proximity_env,
            "camera_occluded_hint": result.camera_occluded_hint,
            "timestamp_ms": int(timestamp_ms),
        }
        if source_id is not None:
            payload["source_id"] = source_id
        if source_label is not None:
            payload["source_label"] = source_label
        if modality_origins is not None:
            payload["modality_origins"] = modality_origins
        if passthrough_raw:
            payload["passthrough_raw"] = True
        return payload


__all__ = ["BridgeFaultInjector", "FaultApplyResult", "MODALITIES"]
