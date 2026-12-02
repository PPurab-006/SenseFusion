"""Strict Pydantic v2 data contracts shared across SenseFusion batches."""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from backend.core.config import (
    FAULT_SCORE_KEYS,
    FEATURES_PER_MODALITY,
    LATENT_DIM,
    MODALITIES,
    NUM_CLASSES,
    NUM_MODALITIES,
)


class ModalityName(str, Enum):
    vision = "vision"
    audio = "audio"
    vibration_imu = "vibration_imu"
    proximity_env = "proximity_env"


class SensorStatus(str, Enum):
    OBSERVED = "OBSERVED"
    DEGRADED = "DEGRADED"
    MISSING = "MISSING"
    RECALIBRATING = "RECALIBRATING"


class FaultType(str, Enum):
    NONE = "NONE"
    HARD_DROPOUT = "HARD_DROPOUT"
    FROZEN_STALE = "FROZEN_STALE"
    SNR_DEGRADED = "SNR_DEGRADED"
    BIAS_DRIFT = "BIAS_DRIFT"
    CONTRADICTION_SPIKE = "CONTRADICTION_SPIKE"


class OperationalGate(str, Enum):
    AUTONOMOUS = "AUTONOMOUS"
    INFERRED_ADVISORY = "INFERRED_ADVISORY"
    SAFE_DEFER = "SAFE_DEFER"


class DataOrigin(str, Enum):
    OBSERVED = "OBSERVED"
    AI_INFERRED = "AI_INFERRED"
    BLENDED_RECALIBRATING = "BLENDED_RECALIBRATING"


class RawModalitySample(BaseModel):
    """Single sensor sample for one modality at one timestamp."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    modality: ModalityName
    values: Optional[list[float]] = None
    timestamp_ms: int = Field(ge=0)
    available: bool

    @field_validator("values")
    @classmethod
    def _validate_values_length(cls, v: Optional[list[float]]) -> Optional[list[float]]:
        if v is not None and len(v) != FEATURES_PER_MODALITY:
            raise ValueError(
                f"Expected {FEATURES_PER_MODALITY} feature values, got {len(v)}"
            )
        return v

    @model_validator(mode="after")
    def _validate_availability_consistency(self) -> "RawModalitySample":
        if self.available and self.values is None:
            raise ValueError("Sample marked available=True cannot have values=None")
        return self


class MultiModalFrame(BaseModel):
    """Synchronized 4-modality frame with optional oracle ground-truth metadata."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    step: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    true_label: Optional[int] = Field(default=None, ge=0, lt=NUM_CLASSES)
    true_latent_state: Optional[list[float]] = None
    oracle_clean_features: Optional[dict[str, list[float]]] = None
    samples: dict[str, RawModalitySample]

    @field_validator("true_latent_state")
    @classmethod
    def _validate_latent_dim(cls, v: Optional[list[float]]) -> Optional[list[float]]:
        if v is not None and len(v) != LATENT_DIM:
            raise ValueError(f"Expected latent dim {LATENT_DIM}, got {len(v)}")
        return v

    @field_validator("oracle_clean_features")
    @classmethod
    def _validate_oracle_features(
        cls, v: Optional[dict[str, list[float]]]
    ) -> Optional[dict[str, list[float]]]:
        if v is None:
            return v
        for mod, vec in v.items():
            if mod not in MODALITIES:
                raise ValueError(f"Unknown modality '{mod}' in oracle_clean_features")
            if len(vec) != FEATURES_PER_MODALITY:
                raise ValueError(
                    f"Oracle feature vector for '{mod}' must have length {FEATURES_PER_MODALITY}"
                )
        return v

    @field_validator("samples")
    @classmethod
    def _validate_samples_dict(
        cls, v: dict[str, RawModalitySample]
    ) -> dict[str, RawModalitySample]:
        if set(v.keys()) != set(MODALITIES):
            raise ValueError(
                f"Frame samples must contain exactly {MODALITIES}, got {tuple(v.keys())}"
            )
        for key, sample in v.items():
            if sample.modality.value != key:
                raise ValueError(
                    f"Sample key '{key}' does not match sample.modality '{sample.modality.value}'"
                )
        return v


class ModalityHealthReport(BaseModel):
    """Health diagnostics for a single modality emitted by the Sentinel."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    modality: ModalityName
    status: SensorStatus
    reliability: float = Field(ge=0.0, le=1.0)
    detected_fault: FaultType
    fault_scores: dict[str, float]
    is_environmental_spike: bool = False
    reason: str

    @field_validator("reliability", mode="before")
    @classmethod
    def _clamp_reliability(cls, v: float) -> float:
        return float(min(1.0, max(0.0, v)))

    @field_validator("fault_scores")
    @classmethod
    def _validate_fault_scores(cls, v: dict[str, float]) -> dict[str, float]:
        if set(v.keys()) != set(FAULT_SCORE_KEYS):
            raise ValueError(
                f"fault_scores must contain keys {FAULT_SCORE_KEYS}, got {tuple(v.keys())}"
            )
        return {k: float(min(1.0, max(0.0, val))) for k, val in v.items()}


class SentinelFrameOutput(BaseModel):
    """Per-frame output produced by SensorHealthSentinel."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    step: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    modality_mask: list[int]
    reliability_weights: dict[str, float]
    reports: dict[str, ModalityHealthReport]
    observed_ratio: float = Field(ge=0.0, le=1.0)

    @field_validator("modality_mask")
    @classmethod
    def _validate_mask(cls, v: list[int]) -> list[int]:
        if len(v) != NUM_MODALITIES:
            raise ValueError(f"modality_mask must have length {NUM_MODALITIES}")
        if any(bit not in (0, 1) for bit in v):
            raise ValueError("modality_mask entries must be binary (0 or 1)")
        return v

    @field_validator("reliability_weights")
    @classmethod
    def _validate_weights(cls, v: dict[str, float]) -> dict[str, float]:
        if set(v.keys()) != set(MODALITIES):
            raise ValueError(
                f"reliability_weights must contain keys {MODALITIES}, got {tuple(v.keys())}"
            )
        return {k: float(min(1.0, max(0.0, val))) for k, val in v.items()}

    @field_validator("reports")
    @classmethod
    def _validate_reports(
        cls, v: dict[str, ModalityHealthReport]
    ) -> dict[str, ModalityHealthReport]:
        if set(v.keys()) != set(MODALITIES):
            raise ValueError(
                f"reports must contain keys {MODALITIES}, got {tuple(v.keys())}"
            )
        return v


class FaultSpec(BaseModel):
    """Configurable fault injection specification for ChaosFaultInjector."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    modality: ModalityName
    fault_type: FaultType
    severity: float = Field(default=1.0, ge=0.0, le=1.0)
    start_step: int = Field(default=0, ge=0)
    end_step: Optional[int] = Field(default=None, ge=0)
    post_recovery_bias: float = 0.0

    @model_validator(mode="after")
    def _validate_step_range(self) -> "FaultSpec":
        if self.end_step is not None and self.end_step < self.start_step:
            raise ValueError("end_step must be >= start_step when provided")
        return self


class RecalibrationStage(str, Enum):
    NONE = "NONE"
    QUARANTINE = "QUARANTINE"
    BIAS_AUDIT = "BIAS_AUDIT"
    TRUST_RAMP = "TRUST_RAMP"


class ModalityReconstruction(BaseModel):
    """Per-modality feature state (observed, AI-inferred, or blended recalibrating)."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    modality: ModalityName
    origin: DataOrigin
    values: list[float]
    raw_values: list[float]
    uncertainty_std: list[float]
    reliability: float = Field(ge=0.0, le=1.0)
    source_modalities: list[str]
    recalibration_stage: RecalibrationStage = RecalibrationStage.NONE
    recalibration_progress: float = Field(default=0.0, ge=0.0, le=1.0)
    estimated_bias_norm: float = Field(default=0.0, ge=0.0)

    @field_validator("values", "raw_values", "uncertainty_std")
    @classmethod
    def _validate_vec6(cls, v: list[float]) -> list[float]:
        if len(v) != FEATURES_PER_MODALITY:
            raise ValueError(
                f"Expected {FEATURES_PER_MODALITY} elements, got {len(v)}"
            )
        return [float(x) for x in v]

    @field_validator("reliability", "recalibration_progress", mode="before")
    @classmethod
    def _clamp_unit(cls, v: float) -> float:
        return float(min(1.0, max(0.0, v)))


class DECFInferenceResult(BaseModel):
    """Complete DECF epistemic fusion, conformal set, and TAO gate output."""

    model_config = ConfigDict(extra="forbid", validate_assignment=True)

    step: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    modality_mask: list[int]
    reliability_weights: dict[str, float]
    sensor_statuses: dict[str, SensorStatus]
    detected_faults: dict[str, FaultType]
    reconstructions: dict[str, ModalityReconstruction]
    predicted_class: int = Field(ge=0, lt=NUM_CLASSES)
    predicted_label: str
    class_probabilities: list[float]
    conformal_prediction_set: list[int]
    conformal_labels: list[str]
    conformal_set_size: int = Field(ge=1, le=NUM_CLASSES)
    combined_vacuity: float = Field(ge=0.0, le=1.0)
    dempster_conflict: float = Field(ge=0.0, le=1.0)
    per_modality_vacuity: dict[str, float]
    epistemic_integrity: float = Field(ge=0.0, le=100.0)
    operational_gate: OperationalGate
    gate_reason: str
    inference_latency_ms: float = Field(ge=0.0)
    true_label: Optional[int] = Field(default=None, ge=0, lt=NUM_CLASSES)
    oracle_clean_features: Optional[dict[str, list[float]]] = None

    @field_validator("modality_mask")
    @classmethod
    def _validate_decf_mask(cls, v: list[int]) -> list[int]:
        if len(v) != NUM_MODALITIES or any(bit not in (0, 1) for bit in v):
            raise ValueError(f"modality_mask must be binary of length {NUM_MODALITIES}")
        return v

    @field_validator("class_probabilities")
    @classmethod
    def _validate_probs(cls, v: list[float]) -> list[float]:
        if len(v) != NUM_CLASSES:
            raise ValueError(f"class_probabilities must have length {NUM_CLASSES}")
        return [float(p) for p in v]

    @field_validator("conformal_prediction_set")
    @classmethod
    def _validate_cset(cls, v: list[int]) -> list[int]:
        if not v or any(c < 0 or c >= NUM_CLASSES for c in v):
            raise ValueError("conformal_prediction_set must be non-empty subset of 0..4")
        return sorted(set(int(c) for c in v))

    @field_validator("per_modality_vacuity")
    @classmethod
    def _validate_mod_vacuity(cls, v: dict[str, float]) -> dict[str, float]:
        if set(v.keys()) != set(MODALITIES):
            raise ValueError(f"per_modality_vacuity must contain keys {MODALITIES}")
        return {k: float(min(1.0, max(0.0, val))) for k, val in v.items()}

    @field_validator("oracle_clean_features")
    @classmethod
    def _validate_decf_oracle(
        cls, v: Optional[dict[str, list[float]]]
    ) -> Optional[dict[str, list[float]]]:
        if v is None:
            return v
        for mod, vec in v.items():
            if mod not in MODALITIES or len(vec) != FEATURES_PER_MODALITY:
                raise ValueError("Invalid oracle_clean_features payload")
        return v
