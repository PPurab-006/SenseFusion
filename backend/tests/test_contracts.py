"""Unit tests for SenseFusion Pydantic v2 contracts and domain config."""

from __future__ import annotations

import warnings

import pytest
from pydantic import ValidationError

from backend.core.config import (
    FAULT_SCORE_KEYS,
    FEATURES_PER_MODALITY,
    LATENT_DIM,
    MODALITIES,
    MODALITY_FEATURES,
    NUM_CLASSES,
    SCENE_CLASSES,
    TOTAL_FEATURES,
)
from backend.core.contracts import (
    DataOrigin,
    FaultSpec,
    FaultType,
    ModalityHealthReport,
    ModalityName,
    MultiModalFrame,
    OperationalGate,
    RawModalitySample,
    SentinelFrameOutput,
    SensorStatus,
)


def _sample(mod: str, available: bool = True, values: list[float] | None = None) -> RawModalitySample:
    return RawModalitySample(
        modality=ModalityName(mod),
        values=values if values is not None else ([0.1, 0.2, 0.3, 0.4, 0.5, 0.6] if available else None),
        timestamp_ms=100,
        available=available,
    )


def test_config_dimensions_and_mappings() -> None:
    assert len(MODALITIES) == 4
    assert sum(len(MODALITY_FEATURES[m]) for m in MODALITIES) == TOTAL_FEATURES == 24
    for m in MODALITIES:
        assert len(MODALITY_FEATURES[m]) == FEATURES_PER_MODALITY == 6
    assert len(SCENE_CLASSES) == NUM_CLASSES == 5
    assert LATENT_DIM == 6


def test_enums_cover_required_values() -> None:
    assert [m.value for m in ModalityName] == list(MODALITIES)
    assert {s.value for s in SensorStatus} == {"OBSERVED", "DEGRADED", "MISSING", "RECALIBRATING"}
    assert {f.value for f in FaultType} == {
        "NONE",
        "HARD_DROPOUT",
        "FROZEN_STALE",
        "SNR_DEGRADED",
        "BIAS_DRIFT",
        "CONTRADICTION_SPIKE",
    }
    assert {g.value for g in OperationalGate} == {"AUTONOMOUS", "INFERRED_ADVISORY", "SAFE_DEFER"}
    assert {d.value for d in DataOrigin} == {"OBSERVED", "AI_INFERRED", "BLENDED_RECALIBRATING"}


def test_raw_sample_validation_and_dropout() -> None:
    ok = _sample("vision", available=True)
    assert len(ok.values) == 6

    dropped = _sample("vision", available=False, values=None)
    assert dropped.values is None

    nan_dropped = _sample("audio", available=False, values=[float("nan")] * 6)
    assert len(nan_dropped.values) == 6

    with pytest.raises(ValidationError):
        RawModalitySample(modality=ModalityName.vision, values=[1.0, 2.0], timestamp_ms=0, available=True)

    with pytest.raises(ValidationError):
        RawModalitySample(modality=ModalityName.vision, values=None, timestamp_ms=0, available=True)


def test_multimodal_frame_and_sentinel_json_roundtrip_zero_warnings() -> None:
    samples = {m: _sample(m) for m in MODALITIES}
    oracle = {m: [0.1, 0.2, 0.3, 0.4, 0.5, 0.6] for m in MODALITIES}
    frame = MultiModalFrame(
        step=3,
        timestamp_ms=300,
        true_label=2,
        true_latent_state=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5],
        oracle_clean_features=oracle,
        samples=samples,
    )

    reports = {
        m: ModalityHealthReport(
            modality=ModalityName(m),
            status=SensorStatus.OBSERVED,
            reliability=1.25,  # should clamp to 1.0
            detected_fault=FaultType.NONE,
            fault_scores={k: 0.0 for k in FAULT_SCORE_KEYS},
            is_environmental_spike=False,
            reason="Nominal",
        )
        for m in MODALITIES
    }
    sentinel_out = SentinelFrameOutput(
        step=3,
        timestamp_ms=300,
        modality_mask=[1, 1, 1, 1],
        reliability_weights={m: 1.0 for m in MODALITIES},
        reports=reports,
        observed_ratio=1.0,
    )
    assert sentinel_out.reports["vision"].reliability == 1.0

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        frame_json = frame.model_dump_json()
        frame_back = MultiModalFrame.model_validate_json(frame_json)
        out_json = sentinel_out.model_dump_json()
        out_back = SentinelFrameOutput.model_validate_json(out_json)

    assert len(caught) == 0
    assert frame_back == frame
    assert out_back == sentinel_out


def test_fault_spec_validation() -> None:
    spec = FaultSpec(
        modality=ModalityName.proximity_env,
        fault_type=FaultType.BIAS_DRIFT,
        severity=0.75,
        start_step=10,
        end_step=40,
        post_recovery_bias=0.5,
    )
    assert spec.severity == 0.75

    with pytest.raises(ValidationError):
        FaultSpec(
            modality=ModalityName.vision,
            fault_type=FaultType.HARD_DROPOUT,
            severity=1.5,
            start_step=0,
        )

    with pytest.raises(ValidationError):
        FaultSpec(
            modality=ModalityName.vision,
            fault_type=FaultType.HARD_DROPOUT,
            severity=0.8,
            start_step=20,
            end_step=10,
        )
