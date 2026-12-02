"""Unit tests for 3-Stage RecalibrationManager handshake."""

from __future__ import annotations

import numpy as np

from backend.core.config import MODALITIES
from backend.core.contracts import (
    DataOrigin,
    FaultType,
    ModalityHealthReport,
    ModalityName,
    RecalibrationStage,
    SentinelFrameOutput,
    SensorStatus,
)
from backend.core.recalibration import RecalibrationManager


def _make_sentinel_out(
    step: int,
    vision_status: SensorStatus,
    vision_w: float,
    vision_fault: FaultType = FaultType.NONE,
) -> SentinelFrameOutput:
    reports = {}
    weights = {}
    mask = []
    for mod in MODALITIES:
        if mod == "vision":
            scores = {
                "dropout": 1.0 if vision_fault == FaultType.HARD_DROPOUT else 0.0,
                "frozen": 0.0,
                "snr": 0.0,
                "drift": 0.0,
                "contradiction": 0.8 if vision_fault == FaultType.CONTRADICTION_SPIKE else 0.0,
            }
            reports[mod] = ModalityHealthReport(
                modality=ModalityName(mod),
                status=vision_status,
                reliability=vision_w,
                detected_fault=vision_fault,
                fault_scores=scores,
                is_environmental_spike=False,
                reason="test",
            )
            weights[mod] = vision_w
            mask.append(0 if vision_w < 0.25 else 1)
        else:
            reports[mod] = ModalityHealthReport(
                modality=ModalityName(mod),
                status=SensorStatus.OBSERVED,
                reliability=1.0,
                detected_fault=FaultType.NONE,
                fault_scores={"dropout": 0.0, "frozen": 0.0, "snr": 0.0, "drift": 0.0, "contradiction": 0.0},
                is_environmental_spike=False,
                reason="ok",
            )
            weights[mod] = 1.0
            mask.append(1)
    return SentinelFrameOutput(
        step=step,
        timestamp_ms=step * 100,
        modality_mask=mask,
        reliability_weights=weights,
        reports=reports,
        observed_ratio=sum(mask) / 4.0,
    )


def test_3stage_handshake_transitions_and_bias_cancellation() -> None:
    mgr = RecalibrationManager(quarantine_frames=3, audit_frames=3, ramp_frames=6)
    true_bias = np.array([1.2, -0.8, 0.5, 1.0, -0.6, 0.9], dtype=np.float64)

    def fake_loo(idx: int, base_x: dict[str, np.ndarray], base_w: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
        return np.zeros(6, dtype=np.float64), np.full(6, 0.35, dtype=np.float64)

    stages_seen: list[RecalibrationStage] = []
    # 1. Clean baseline (steps 0..2)
    for step in range(3):
        raw = {m: np.zeros(6) for m in MODALITIES}
        avail = {m: True for m in MODALITIES}
        sout = _make_sentinel_out(step, SensorStatus.OBSERVED, 1.0)
        out = mgr.step(raw, avail, sout, fake_loo)
        if not stages_seen or stages_seen[-1] != out["vision"].stage:
            stages_seen.append(out["vision"].stage)

    # 2. Hard dropout (steps 3..6)
    for step in range(3, 7):
        raw = {m: (None if m == "vision" else np.zeros(6)) for m in MODALITIES}
        avail = {m: (m != "vision") for m in MODALITIES}
        sout = _make_sentinel_out(step, SensorStatus.MISSING, 0.0, FaultType.HARD_DROPOUT)
        out = mgr.step(raw, avail, sout, fake_loo)
        assert out["vision"].origin == DataOrigin.AI_INFERRED
        assert out["vision"].effective_w == 0.0

    # 3. Return with post_recovery_bias (steps 7..20)
    ramp_weights = []
    for step in range(7, 21):
        raw = {m: (true_bias.copy() if m == "vision" else np.zeros(6)) for m in MODALITIES}
        avail = {m: True for m in MODALITIES}
        # Sentinel flags bias as contradiction until bias is locked
        status = SensorStatus.OBSERVED if mgr.is_bias_locked("vision") else SensorStatus.MISSING
        w_s = 1.0 if mgr.is_bias_locked("vision") else 0.1
        fault = FaultType.NONE if mgr.is_bias_locked("vision") else FaultType.CONTRADICTION_SPIKE
        sout = _make_sentinel_out(step, status, w_s, fault)
        out = mgr.step(raw, avail, sout, fake_loo)
        v_out = out["vision"]
        if not stages_seen or stages_seen[-1] != v_out.stage:
            stages_seen.append(v_out.stage)
        if v_out.stage == RecalibrationStage.TRUST_RAMP:
            ramp_weights.append(v_out.effective_w)
        if step >= 19:
            # Bias canceled accurately after handshake completes
            assert np.allclose(v_out.values_std, np.zeros(6), atol=1e-5)
            assert v_out.origin == DataOrigin.OBSERVED
            assert v_out.stage == RecalibrationStage.NONE

    assert stages_seen == [
        RecalibrationStage.NONE,
        RecalibrationStage.QUARANTINE,
        RecalibrationStage.BIAS_AUDIT,
        RecalibrationStage.TRUST_RAMP,
        RecalibrationStage.NONE,
    ]
    assert len(ramp_weights) == 6
    assert all(ramp_weights[i] < ramp_weights[i + 1] for i in range(5))
    assert np.isclose(ramp_weights[-1], 1.0)
