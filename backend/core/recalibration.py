"""3-Stage Recalibration Handshake: Quarantine -> Bias Audit -> Smooth Trust Ramp."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Optional

import numpy as np

from backend.core.config import FEATURES_PER_MODALITY, MODALITIES
from backend.core.contracts import (
    DataOrigin,
    FaultType,
    RecalibrationStage,
    SentinelFrameOutput,
    SensorStatus,
)


@dataclass
class _ModalityRecalState:
    phase: str = "IDLE"  # IDLE, MISSING_ACTIVE, QUARANTINE, BIAS_AUDIT, TRUST_RAMP
    missing_streak: int = 0
    quarantine_count: int = 0
    audit_pass_count: int = 0
    ramp_step: int = 0
    raw_buffer: list[np.ndarray] = field(default_factory=list)
    mu_buffer: list[np.ndarray] = field(default_factory=list)
    sigma_buffer: list[np.ndarray] = field(default_factory=list)
    candidate_bias: np.ndarray = field(
        default_factory=lambda: np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
    )
    locked_bias: np.ndarray = field(
        default_factory=lambda: np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
    )
    bias_locked: bool = False


@dataclass
class RecalibrationModalityOutput:
    """Resolved standardized state and metadata for one modality after handshake."""

    modality: str
    values_std: np.ndarray
    uncertainty_std: np.ndarray
    effective_w: float
    origin: DataOrigin
    stage: RecalibrationStage
    progress: float
    estimated_bias_norm: float
    sensor_status: SensorStatus
    source_modalities: list[str]


LooReconstructFn = Callable[
    [int, dict[str, np.ndarray], dict[str, float]],
    tuple[np.ndarray, np.ndarray],
]


class RecalibrationManager:
    """Manages post-outage sensor re-entry across 3 verification stages."""

    def __init__(
        self,
        quarantine_frames: int = 3,
        audit_frames: int = 3,
        ramp_frames: int = 6,
        nis_threshold: float = 3.5,
        missing_trigger_frames: int = 2,
    ) -> None:
        self.quarantine_frames = quarantine_frames
        self.audit_frames = audit_frames
        self.ramp_frames = ramp_frames
        self.nis_threshold = nis_threshold
        self.missing_trigger_frames = missing_trigger_frames
        self._states: dict[str, _ModalityRecalState] = {}
        self.reset()

    def reset(self) -> None:
        self._states = {mod: _ModalityRecalState() for mod in MODALITIES}

    def is_bias_locked(self, modality: str) -> bool:
        return self._states[modality].bias_locked

    def get_locked_bias(self, modality: str) -> np.ndarray:
        return self._states[modality].locked_bias.copy()

    def get_stage(self, modality: str) -> RecalibrationStage:
        phase = self._states[modality].phase
        if phase in ("QUARANTINE", "BIAS_AUDIT", "TRUST_RAMP"):
            return RecalibrationStage(phase)
        return RecalibrationStage.NONE

    @staticmethod
    def _is_returning_cleanly(
        available: bool,
        raw_vec: Optional[np.ndarray],
        sentinel_report_fault: FaultType,
        frozen_score: float,
        snr_score: float,
    ) -> bool:
        if not available or raw_vec is None or not np.all(np.isfinite(raw_vec)):
            return False
        if sentinel_report_fault in (FaultType.HARD_DROPOUT, FaultType.FROZEN_STALE, FaultType.SNR_DEGRADED):
            return False
        if frozen_score >= 0.50 or snr_score >= 0.50:
            return False
        return True

    def step(
        self,
        raw_std_by_mod: dict[str, Optional[np.ndarray]],
        available_by_mod: dict[str, bool],
        sentinel_out: SentinelFrameOutput,
        loo_reconstruct_fn: LooReconstructFn,
        channel_std: Optional[dict[str, np.ndarray]] = None,
    ) -> dict[str, RecalibrationModalityOutput]:
        """Advance handshake state machine by 1 frame across all 4 modalities."""
        # First pass: update phase transitions for MISSING -> QUARANTINE or new outages
        for mod in MODALITIES:
            st = self._states[mod]
            rep = sentinel_out.reports[mod]
            raw_vec = raw_std_by_mod[mod]
            avail = available_by_mod[mod]
            clean_return = self._is_returning_cleanly(
                avail,
                raw_vec,
                rep.detected_fault,
                rep.fault_scores["frozen"],
                rep.fault_scores["snr"],
            )

            # Handle active outage / re-failure
            if not avail or raw_vec is None or not np.all(np.isfinite(raw_vec)):
                st.missing_streak += 1
                if st.missing_streak >= self.missing_trigger_frames or st.phase != "IDLE":
                    st.phase = "MISSING_ACTIVE"
                    st.quarantine_count = 0
                    st.audit_pass_count = 0
                    st.ramp_step = 0
                    st.raw_buffer.clear()
                    st.mu_buffer.clear()
                    st.sigma_buffer.clear()
                    st.bias_locked = False
                    st.locked_bias = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
                    st.candidate_bias = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
                continue

            # If sensor is still non-clean/missing while IDLE or MISSING_ACTIVE, stay/enter MISSING_ACTIVE
            if rep.status == SensorStatus.MISSING and (
                st.phase == "IDLE" or (st.phase == "MISSING_ACTIVE" and not clean_return)
            ):
                st.missing_streak += 1
                if st.missing_streak >= self.missing_trigger_frames:
                    st.phase = "MISSING_ACTIVE"
                    st.bias_locked = False
                    st.locked_bias = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
                continue

            if st.phase == "MISSING_ACTIVE":
                if clean_return:
                    # Enter Stage 1: QUARANTINE
                    st.phase = "QUARANTINE"
                    st.missing_streak = 0
                    st.quarantine_count = 0
                    st.audit_pass_count = 0
                    st.ramp_step = 0
                    st.raw_buffer.clear()
                    st.mu_buffer.clear()
                    st.sigma_buffer.clear()
                else:
                    st.missing_streak += 1
            elif st.phase == "IDLE":
                if rep.reliability < 0.25:
                    st.missing_streak += 1
                    if st.missing_streak >= self.missing_trigger_frames:
                        st.phase = "MISSING_ACTIVE"
                else:
                    st.missing_streak = 0
            elif st.phase in ("QUARANTINE", "BIAS_AUDIT", "TRUST_RAMP"):
                # If sensor goes noisy/frozen again during handshake, re-quarantine or drop
                if not clean_return:
                    st.phase = "MISSING_ACTIVE"
                    st.missing_streak = self.missing_trigger_frames
                    st.quarantine_count = 0
                    st.audit_pass_count = 0
                    st.ramp_step = 0
                    st.bias_locked = False
                    st.locked_bias = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)

        # Build base fusion inputs for LOO reconstruction (sensors in MISSING/QUARANTINE/BIAS_AUDIT
        # have effective_w = 0.0 so they never pollute donor reconstructions!)
        base_x: dict[str, np.ndarray] = {}
        base_w: dict[str, float] = {}
        for mod in MODALITIES:
            st = self._states[mod]
            rep = sentinel_out.reports[mod]
            raw_vec = raw_std_by_mod[mod]
            if (
                raw_vec is None
                or not np.all(np.isfinite(raw_vec))
                or st.phase in ("MISSING_ACTIVE", "QUARANTINE", "BIAS_AUDIT")
                or rep.status == SensorStatus.MISSING
            ):
                base_x[mod] = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
                base_w[mod] = 0.0
            else:
                vec = raw_vec - (st.locked_bias if st.bias_locked else 0.0)
                base_x[mod] = vec
                if st.phase == "TRUST_RAMP":
                    next_k = min(self.ramp_frames, st.ramp_step + 1)
                    beta = 0.5 * (1.0 - math.cos(math.pi * next_k / float(self.ramp_frames)))
                    base_w[mod] = float(beta * rep.reliability)
                else:
                    base_w[mod] = float(rep.reliability)

        outputs: dict[str, RecalibrationModalityOutput] = {}
        active_donors_global = [m for m in MODALITIES if base_w[m] > 0.0]

        for idx, mod in enumerate(MODALITIES):
            st = self._states[mod]
            rep = sentinel_out.reports[mod]
            raw_vec = raw_std_by_mod[mod]
            donors_excl = [m for m in active_donors_global if m != mod]

            # Only run LOO reconstruction when modality needs reconstruction or handshake
            needs_recon = (
                st.phase in ("MISSING_ACTIVE", "QUARANTINE", "BIAS_AUDIT", "TRUST_RAMP")
                or rep.status != SensorStatus.OBSERVED
            )
            if needs_recon:
                mu_hat, sigma_hat = loo_reconstruct_fn(idx, base_x, base_w)
            else:
                mu_hat = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)
                sigma_hat = np.zeros(FEATURES_PER_MODALITY, dtype=np.float64)

            if st.phase == "MISSING_ACTIVE" or (
                st.phase == "IDLE" and (rep.status == SensorStatus.MISSING or raw_vec is None)
            ):
                outputs[mod] = RecalibrationModalityOutput(
                    modality=mod,
                    values_std=mu_hat,
                    uncertainty_std=sigma_hat,
                    effective_w=0.0,
                    origin=DataOrigin.AI_INFERRED,
                    stage=RecalibrationStage.NONE,
                    progress=0.0,
                    estimated_bias_norm=0.0,
                    sensor_status=SensorStatus.MISSING,
                    source_modalities=donors_excl,
                )
                continue

            if st.phase == "QUARANTINE":
                assert raw_vec is not None
                st.quarantine_count += 1
                st.raw_buffer.append(raw_vec.copy())
                st.mu_buffer.append(mu_hat.copy())
                st.sigma_buffer.append(sigma_hat.copy())

                progress = float(st.quarantine_count) / float(
                    self.quarantine_frames + self.audit_frames + self.ramp_frames
                )
                est_bias = np.mean(
                    np.stack(st.raw_buffer) - np.stack(st.mu_buffer), axis=0
                )
                outputs[mod] = RecalibrationModalityOutput(
                    modality=mod,
                    values_std=mu_hat,
                    uncertainty_std=sigma_hat,
                    effective_w=0.0,
                    origin=DataOrigin.AI_INFERRED,
                    stage=RecalibrationStage.QUARANTINE,
                    progress=progress,
                    estimated_bias_norm=float(np.linalg.norm(est_bias)),
                    sensor_status=SensorStatus.RECALIBRATING,
                    source_modalities=donors_excl,
                )
                if st.quarantine_count >= self.quarantine_frames:
                    st.phase = "BIAS_AUDIT"
                    st.audit_pass_count = 0
                continue

            if st.phase == "BIAS_AUDIT":
                assert raw_vec is not None
                st.raw_buffer.append(raw_vec.copy())
                st.mu_buffer.append(mu_hat.copy())
                st.sigma_buffer.append(sigma_hat.copy())
                # Keep sliding window of recent recovery frames
                max_buf = self.quarantine_frames + self.audit_frames + 2
                if len(st.raw_buffer) > max_buf:
                    st.raw_buffer.pop(0)
                    st.mu_buffer.pop(0)
                    st.sigma_buffer.pop(0)

                delta_hat = np.mean(
                    np.stack(st.raw_buffer) - np.stack(st.mu_buffer), axis=0
                )
                st.candidate_bias = delta_hat
                x_corr = raw_vec - delta_hat
                nis_rec = float(
                    np.mean(((x_corr - mu_hat) ** 2) / (sigma_hat**2 + 0.15))
                )

                if nis_rec < self.nis_threshold:
                    st.audit_pass_count += 1
                else:
                    st.audit_pass_count = 0

                total_steps = self.quarantine_frames + self.audit_frames + self.ramp_frames
                progress = float(self.quarantine_frames + st.audit_pass_count) / float(
                    total_steps
                )
                outputs[mod] = RecalibrationModalityOutput(
                    modality=mod,
                    values_std=mu_hat,
                    uncertainty_std=sigma_hat,
                    effective_w=0.0,
                    origin=DataOrigin.AI_INFERRED,
                    stage=RecalibrationStage.BIAS_AUDIT,
                    progress=progress,
                    estimated_bias_norm=float(np.linalg.norm(delta_hat)),
                    sensor_status=SensorStatus.RECALIBRATING,
                    source_modalities=donors_excl,
                )
                if st.audit_pass_count >= self.audit_frames:
                    st.locked_bias = delta_hat.copy()
                    st.bias_locked = True
                    st.phase = "TRUST_RAMP"
                    st.ramp_step = 0
                continue

            if st.phase == "TRUST_RAMP":
                assert raw_vec is not None
                st.ramp_step += 1
                beta = 0.5 * (
                    1.0 - math.cos(math.pi * float(st.ramp_step) / float(self.ramp_frames))
                )
                x_corr = raw_vec - st.locked_bias
                x_blend = beta * x_corr + (1.0 - beta) * mu_hat
                unc_blend = (1.0 - beta) * sigma_hat
                eff_w = float(beta * rep.reliability)

                total_steps = self.quarantine_frames + self.audit_frames + self.ramp_frames
                progress = float(
                    self.quarantine_frames + self.audit_frames + st.ramp_step
                ) / float(total_steps)

                outputs[mod] = RecalibrationModalityOutput(
                    modality=mod,
                    values_std=x_blend,
                    uncertainty_std=unc_blend,
                    effective_w=eff_w,
                    origin=(
                        DataOrigin.OBSERVED
                        if beta >= 1.0 - 1e-6
                        else DataOrigin.BLENDED_RECALIBRATING
                    ),
                    stage=RecalibrationStage.TRUST_RAMP,
                    progress=min(1.0, progress),
                    estimated_bias_norm=float(np.linalg.norm(st.locked_bias)),
                    sensor_status=(
                        SensorStatus.OBSERVED
                        if beta >= 1.0 - 1e-6
                        else SensorStatus.RECALIBRATING
                    ),
                    source_modalities=donors_excl if beta < 1.0 - 1e-6 else [],
                )
                if st.ramp_step >= self.ramp_frames:
                    st.phase = "IDLE"
                    st.ramp_step = 0
                continue

            # IDLE (normal OBSERVED or DEGRADED)
            assert raw_vec is not None
            x_corr = raw_vec - (st.locked_bias if st.bias_locked else 0.0)
            if rep.status == SensorStatus.DEGRADED:
                # Blend partially degraded sensor softly with reconstruction or keep observed with uncertainty
                outputs[mod] = RecalibrationModalityOutput(
                    modality=mod,
                    values_std=x_corr,
                    uncertainty_std=(1.0 - rep.reliability) * sigma_hat,
                    effective_w=float(rep.reliability),
                    origin=DataOrigin.OBSERVED,
                    stage=RecalibrationStage.NONE,
                    progress=0.0,
                    estimated_bias_norm=float(np.linalg.norm(st.locked_bias)) if st.bias_locked else 0.0,
                    sensor_status=SensorStatus.DEGRADED,
                    source_modalities=[],
                )
            else:
                outputs[mod] = RecalibrationModalityOutput(
                    modality=mod,
                    values_std=x_corr,
                    uncertainty_std=np.zeros(FEATURES_PER_MODALITY, dtype=np.float64),
                    effective_w=float(rep.reliability),
                    origin=DataOrigin.OBSERVED,
                    stage=RecalibrationStage.NONE,
                    progress=0.0,
                    estimated_bias_norm=float(np.linalg.norm(st.locked_bias)) if st.bias_locked else 0.0,
                    sensor_status=SensorStatus.OBSERVED,
                    source_modalities=[],
                )

        return outputs
