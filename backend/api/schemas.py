"""Pydantic v2 API request, response, WebSocket, and Narrator schemas."""

from __future__ import annotations

from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator

from backend.core.config import FEATURES_PER_MODALITY
from backend.core.contracts import (
    DECFInferenceResult,
    FaultSpec,
    FaultType,
    ModalityName,
    OperationalGate,
)


class StreamMode(str, Enum):
    REPLAY = "REPLAY"
    LIVE_EDGE = "LIVE_EDGE"


class EventSeverity(str, Enum):
    INFO = "INFO"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"
    SUCCESS = "SUCCESS"


class SystemEvent(BaseModel):
    """Structured event emitted on fault, recalibration, or gate transitions."""

    model_config = ConfigDict(extra="forbid")

    id: str
    step: int = Field(ge=0)
    timestamp_ms: int = Field(ge=0)
    category: str
    severity: EventSeverity
    modality: Optional[str] = None
    message: str


class StreamState(BaseModel):
    """Current state of the 10 Hz SenseFusion streaming engine."""

    model_config = ConfigDict(extra="forbid")

    mode: StreamMode
    scenario: str
    running: bool
    speed: float = Field(gt=0.0)
    oracle_peek: bool
    step: int = Field(ge=0)
    fps_actual: float = Field(ge=0.0)
    live_calibrated: bool
    live_calibration_progress: float = Field(ge=0.0, le=1.0)
    active_source: str = "replay_sim"
    source_label: str = "REPLAY SIM"
    active_model_domain: str = "STREET_HAZARD"
    modality_origins: dict[str, str] = Field(default_factory=dict)
    class_names: list[str] = Field(default_factory=list)
    coverage_floor_pct: float = 88.6
    coverage_nominal_pct: float = 90.0


class StreamPacket(BaseModel):
    """WebSocket frame packet containing inference, stream state, faults, and events."""

    model_config = ConfigDict(extra="forbid")

    type: str = "frame"
    inference: DECFInferenceResult
    stream_state: StreamState
    active_faults: list[FaultSpec]
    new_events: list[SystemEvent]


class StreamControlRequest(BaseModel):
    """Control command for starting, pausing, resetting, or switching stream mode."""

    model_config = ConfigDict(extra="forbid")

    action: str
    scenario: Optional[str] = None
    speed: Optional[float] = Field(default=None, gt=0.0, le=10.0)
    oracle_peek: Optional[bool] = None
    mode: Optional[StreamMode] = None


class InjectFaultRequest(BaseModel):
    """Live fault injection request targeting one modality."""

    model_config = ConfigDict(extra="forbid")

    modality: ModalityName
    fault_type: FaultType
    severity: float = Field(default=0.85, ge=0.0, le=1.0)
    duration_steps: Optional[int] = Field(default=None, ge=1)
    post_recovery_bias: float = 0.0


class RecoverFaultRequest(BaseModel):
    """Trigger immediate sensor recovery (optionally with lingering post-recovery bias)."""

    model_config = ConfigDict(extra="forbid")

    modality: ModalityName
    post_recovery_bias: float = 0.0


def _check_opt_vec6(v: Optional[list[float]]) -> Optional[list[float]]:
    if v is not None and len(v) != FEATURES_PER_MODALITY:
        raise ValueError(f"Expected {FEATURES_PER_MODALITY} values, got {len(v)}")
    return [float(x) for x in v] if v is not None else None


class LiveEdgeInput(BaseModel):
    """Live browser/edge/simulator camera & sensor feature payload for LIVE_EDGE ingestion."""

    model_config = ConfigDict(extra="forbid")

    vision: Optional[list[float]] = None
    audio: Optional[list[float]] = None
    vibration_imu: Optional[list[float]] = None
    proximity_env: Optional[list[float]] = None
    camera_occluded_hint: bool = False
    timestamp_ms: Optional[int] = Field(default=None, ge=0)
    source_id: Optional[str] = None
    source_label: Optional[str] = None
    modality_origins: Optional[dict[str, str]] = None
    passthrough_raw: bool = False

    _val_v = field_validator("vision")(_check_opt_vec6)
    _val_a = field_validator("audio")(_check_opt_vec6)
    _val_i = field_validator("vibration_imu")(_check_opt_vec6)
    _val_p = field_validator("proximity_env")(_check_opt_vec6)


class NarratorTelemetry(BaseModel):
    """Token and latency telemetry for an on-demand IncidentBrief generation."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    mode: str
    prompt_tokens: int = Field(ge=0)
    output_tokens: int = Field(ge=0)
    total_tokens: int = Field(ge=0)
    latency_ms: float = Field(ge=0.0)
    timestamp_ms: int = Field(ge=0)


class IncidentBrief(BaseModel):
    """Structured incident brief synthesized by EpistemicNarrator."""

    model_config = ConfigDict(extra="forbid")

    scenario_label: str
    headline: str
    epistemic_summary: str
    observed_facts: list[str]
    inferred_estimates: list[str]
    recommended_action: str
    active_gate: OperationalGate
    dominant_uncertainty_source: str
    telemetry: NarratorTelemetry


class NarratorBriefRequest(BaseModel):
    """Optional request body for POST /api/narrator/brief."""

    model_config = ConfigDict(extra="forbid")

    scenario: Optional[str] = None


class ScenarioMetadata(BaseModel):
    """Metadata describing a selectable replay/demo scenario."""

    model_config = ConfigDict(extra="forbid")

    id: str
    name: str
    description: str
    fault_timeline: list[dict[str, Any]]
    demo_talking_points: list[str]


class SwitchDomainRequest(BaseModel):
    domain: Literal["STREET_HAZARD", "DRONE_GAZEBO"]
