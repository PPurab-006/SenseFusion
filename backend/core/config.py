"""Domain constants and shared configuration for SenseFusion: Epistemic Shield."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

PHYSICS_SEED: int = 42

MODALITIES: tuple[str, ...] = (
    "vision",
    "audio",
    "vibration_imu",
    "proximity_env",
)

MODALITY_FEATURES: dict[str, list[str]] = {
    "vision": [
        "optical_flow_mag",
        "edge_density",
        "luminance_mean",
        "luminance_mod",
        "loom_rate",
        "scene_entropy",
    ],
    "audio": [
        "rms_db",
        "low_band_energy",
        "mid_speech_energy",
        "high_siren_energy",
        "spectral_centroid",
        "zero_crossing_rate",
    ],
    "vibration_imu": [
        "accel_mag",
        "jerk_norm",
        "gyro_yaw_rate",
        "ground_vib_rms",
        "stride_cadence",
        "pitch_tilt",
    ],
    "proximity_env": [
        "min_range_m",
        "closing_velocity",
        "radial_spread",
        "thermal_ambient_c",
        "baro_delta",
        "rf_density",
    ],
}

SCENE_CLASSES: dict[int, str] = {
    0: "SAFE_CLEAR",
    1: "APPROACHING_VEHICLE",
    2: "CROWD_CONGESTION",
    3: "OBSTACLE_IMPACT_RISK",
    4: "EMERGENCY_SIREN_HAZARD",
}

LATENT_VAR_NAMES: tuple[str, ...] = (
    "proximity_intensity",
    "closing_speed",
    "crowd_density",
    "acoustic_hazard",
    "mechanical_energy",
    "illumination_visibility",
)

NUM_MODALITIES: int = len(MODALITIES)
FEATURES_PER_MODALITY: int = 6
TOTAL_FEATURES: int = NUM_MODALITIES * FEATURES_PER_MODALITY
LATENT_DIM: int = len(LATENT_VAR_NAMES)
NUM_CLASSES: int = len(SCENE_CLASSES)

SAMPLE_RATE_HZ: int = 10
STEP_INTERVAL_MS: int = 100

FAULT_SCORE_KEYS: tuple[str, ...] = (
    "dropout",
    "frozen",
    "snr",
    "drift",
    "contradiction",
)

DEFAULT_RELIABILITY_MISSING_THRESHOLD: float = 0.25
DEFAULT_RELIABILITY_DEGRADED_THRESHOLD: float = 0.75
