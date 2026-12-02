"""Stateful Chaos Fault Injector and canonical failure scenarios."""

from __future__ import annotations

from typing import Iterable, Iterator, Optional, Sequence

import numpy as np

from backend.core.config import FEATURES_PER_MODALITY, MODALITIES
from backend.core.contracts import (
    FaultSpec,
    FaultType,
    ModalityName,
    MultiModalFrame,
    RawModalitySample,
)

# Physical per-channel reference scales matching CoupledEnvironmentSimulator
DEFAULT_CHANNEL_SCALES: dict[str, np.ndarray] = {
    "vision": np.array([0.85, 0.18, 0.20, 0.12, 0.22, 0.75], dtype=np.float64),
    "audio": np.array([9.5, 0.18, 0.18, 0.20, 420.0, 0.07], dtype=np.float64),
    "vibration_imu": np.array([0.85, 0.65, 0.22, 0.15, 0.42, 0.06], dtype=np.float64),
    "proximity_env": np.array([3.2, 1.15, 0.20, 2.1, 0.08, 0.22], dtype=np.float64),
}

DEFAULT_CHANNEL_CENTERS: dict[str, np.ndarray] = {
    "vision": np.array([1.8, 0.45, 0.55, 0.18, 0.25, 3.2], dtype=np.float64),
    "audio": np.array([62.0, 0.42, 0.40, 0.22, 1450.0, 0.18], dtype=np.float64),
    "vibration_imu": np.array([9.95, 1.40, 0.35, 0.28, 1.65, 0.08], dtype=np.float64),
    "proximity_env": np.array([8.5, 1.60, 0.45, 23.0, 0.12, 0.38], dtype=np.float64),
}


class ChaosFaultInjector:
    """Stateful fault injector wrapping any MultiModalFrame stream.

    Injects HARD_DROPOUT, FROZEN_STALE, SNR_DEGRADED, BIAS_DRIFT, and
    CONTRADICTION_SPIKE while preserving `oracle_clean_features` untouched.
    """

    def __init__(
        self,
        faults: Optional[Sequence[FaultSpec]] = None,
        seed: int = 777,
        channel_scales: Optional[dict[str, Sequence[float]]] = None,
        channel_centers: Optional[dict[str, Sequence[float]]] = None,
        drift_rate: float = 0.25,
        dropout_nan_payload: bool = False,
    ) -> None:
        self.faults: list[FaultSpec] = list(faults) if faults else []
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.drift_rate = drift_rate
        self.dropout_nan_payload = dropout_nan_payload

        self.channel_scales: dict[str, np.ndarray] = {
            mod: np.asarray(
                channel_scales[mod] if channel_scales and mod in channel_scales else DEFAULT_CHANNEL_SCALES[mod],
                dtype=np.float64,
            )
            for mod in MODALITIES
        }
        self.channel_centers: dict[str, np.ndarray] = {
            mod: np.asarray(
                channel_centers[mod] if channel_centers and mod in channel_centers else DEFAULT_CHANNEL_CENTERS[mod],
                dtype=np.float64,
            )
            for mod in MODALITIES
        }

        # State buffers keyed by modality name
        self._last_observed: dict[str, Optional[np.ndarray]] = {mod: None for mod in MODALITIES}
        self._frozen_latched: dict[str, Optional[np.ndarray]] = {mod: None for mod in MODALITIES}
        self._post_recovery_offsets: dict[str, float] = {mod: 0.0 for mod in MODALITIES}
        self._completed_fault_ids: set[int] = set()

    def reset(self) -> None:
        """Reset stateful latches, offsets, and RNG."""
        self.rng = np.random.default_rng(self.seed)
        self._last_observed = {mod: None for mod in MODALITIES}
        self._frozen_latched = {mod: None for mod in MODALITIES}
        self._post_recovery_offsets = {mod: 0.0 for mod in MODALITIES}
        self._completed_fault_ids = set()

    def add_fault(self, spec: FaultSpec) -> None:
        self.faults.append(spec)

    def set_faults(self, specs: Sequence[FaultSpec]) -> None:
        self.faults = list(specs)
        self.reset()

    @staticmethod
    def _is_active(spec: FaultSpec, step: int) -> bool:
        if step < spec.start_step:
            return False
        if spec.end_step is not None and step > spec.end_step:
            return False
        return True

    def _update_post_recovery_offsets(self, step: int) -> None:
        for spec in self.faults:
            spec_id = id(spec)
            if (
                spec.end_step is not None
                and step > spec.end_step
                and spec_id not in self._completed_fault_ids
            ):
                self._completed_fault_ids.add(spec_id)
                if spec.post_recovery_bias != 0.0:
                    self._post_recovery_offsets[spec.modality.value] += spec.post_recovery_bias

    def apply(self, frame: MultiModalFrame) -> MultiModalFrame:
        """Apply all active faults at `frame.step` without mutating oracle fields."""
        step = frame.step
        self._update_post_recovery_offsets(step)

        # Deep copy oracle_clean_features so caller's oracle remains pristine
        oracle_copy = (
            {m: list(vals) for m, vals in frame.oracle_clean_features.items()}
            if frame.oracle_clean_features is not None
            else None
        )

        new_samples: dict[str, RawModalitySample] = {}

        for mod in MODALITIES:
            orig = frame.samples[mod]
            active_specs = [
                spec
                for spec in self.faults
                if spec.modality.value == mod and self._is_active(spec, step) and spec.fault_type != FaultType.NONE
            ]

            if not orig.available or orig.values is None:
                new_samples[mod] = orig.model_copy(deep=True)
                continue

            clean_vec = np.asarray(orig.values, dtype=np.float64)
            scale = self.channel_scales[mod]
            center = self.channel_centers[mod]

            if not active_specs:
                # Release frozen latch once frozen fault ends
                self._frozen_latched[mod] = None
                offset = self._post_recovery_offsets[mod]
                recovered_vec = clean_vec + offset * scale
                self._last_observed[mod] = recovered_vec.copy()
                new_samples[mod] = RawModalitySample(
                    modality=ModalityName(mod),
                    values=[float(v) for v in recovered_vec],
                    timestamp_ms=orig.timestamp_ms,
                    available=True,
                )
                continue

            # If HARD_DROPOUT is among active faults, it dominates
            dropout_spec = next(
                (s for s in active_specs if s.fault_type == FaultType.HARD_DROPOUT),
                None,
            )
            if dropout_spec is not None:
                self._frozen_latched[mod] = None
                if self.dropout_nan_payload:
                    new_samples[mod] = RawModalitySample(
                        modality=ModalityName(mod),
                        values=[float("nan")] * FEATURES_PER_MODALITY,
                        timestamp_ms=orig.timestamp_ms,
                        available=False,
                    )
                else:
                    new_samples[mod] = RawModalitySample(
                        modality=ModalityName(mod),
                        values=None,
                        timestamp_ms=orig.timestamp_ms,
                        available=False,
                    )
                continue

            # Start from current clean vector (plus any prior post-recovery bias)
            corrupted = clean_vec.copy() + self._post_recovery_offsets[mod] * scale
            is_frozen = False

            for spec in active_specs:
                sev = float(spec.severity)
                elapsed = step - spec.start_step + 1

                if spec.fault_type == FaultType.FROZEN_STALE:
                    is_frozen = True
                    if self._frozen_latched[mod] is None:
                        base = (
                            self._last_observed[mod].copy()
                            if self._last_observed[mod] is not None
                            else corrupted.copy()
                        )
                        self._frozen_latched[mod] = base
                    jitter = self.rng.uniform(-1e-6, 1e-6, size=FEATURES_PER_MODALITY)
                    corrupted = self._frozen_latched[mod] + jitter

                elif spec.fault_type == FaultType.SNR_DEGRADED:
                    if mod == "vision":
                        # Lens occlusion / darkness: crush luminance_mean (idx 2) & edge_density (idx 1)
                        attenuation = 1.0 - 0.78 * sev
                        corrupted = center + attenuation * (corrupted - center)
                        corrupted[1] *= max(0.12, 1.0 - 0.85 * sev)
                        corrupted[2] *= max(0.08, 1.0 - 0.90 * sev)
                        corrupted += self.rng.normal(0.0, 2.2 * sev, size=FEATURES_PER_MODALITY) * scale
                    elif mod == "audio":
                        # Broadband static + clipping on RMS/siren bands
                        corrupted += self.rng.normal(0.0, 2.4 * sev, size=FEATURES_PER_MODALITY) * scale
                        corrupted[0] += 1.4 * sev * scale[0]
                    else:
                        attenuation = 1.0 - 0.45 * sev
                        corrupted = center + attenuation * (corrupted - center)
                        corrupted += self.rng.normal(0.0, 2.3 * sev, size=FEATURES_PER_MODALITY) * scale

                elif spec.fault_type == FaultType.BIAS_DRIFT:
                    # Progressive monotonic ramp across channels
                    drift_mag = sev * self.drift_rate * elapsed
                    corrupted += drift_mag * scale

                elif spec.fault_type == FaultType.CONTRADICTION_SPIKE:
                    # Replace with physically opposing regime signature (invert deviation from center)
                    deviation = corrupted - center
                    opposing = center - 1.6 * deviation
                    spike_dir = np.array([1.0, -1.0, 1.0, 1.0, -1.0, 1.0], dtype=np.float64)
                    if np.mean(np.abs(deviation / scale)) < 0.8:
                        opposing += spike_dir * (3.2 * sev) * scale
                    else:
                        opposing += spike_dir * (2.6 * sev) * scale
                    corrupted = opposing

            if not is_frozen:
                self._frozen_latched[mod] = None
                self._last_observed[mod] = corrupted.copy()

            new_samples[mod] = RawModalitySample(
                modality=ModalityName(mod),
                values=[float(v) for v in corrupted],
                timestamp_ms=orig.timestamp_ms,
                available=True,
            )

        return MultiModalFrame(
            step=frame.step,
            timestamp_ms=frame.timestamp_ms,
            true_label=frame.true_label,
            true_latent_state=list(frame.true_latent_state) if frame.true_latent_state is not None else None,
            oracle_clean_features=oracle_copy,
            samples=new_samples,
        )

    def inject_stream(self, frames: Iterable[MultiModalFrame]) -> Iterator[MultiModalFrame]:
        """Wrap an iterable/generator of MultiModalFrame objects."""
        for frame in frames:
            yield self.apply(frame)


def scenario_camera_occlusion_and_recovery() -> list[FaultSpec]:
    """Clean -> Vision Hard Dropout -> Vision Recovery with post-outage bias."""
    return [
        FaultSpec(
            modality=ModalityName.vision,
            fault_type=FaultType.HARD_DROPOUT,
            severity=1.0,
            start_step=60,
            end_step=149,
            post_recovery_bias=0.85,
        )
    ]


def scenario_multi_degradation_cascade() -> list[FaultSpec]:
    """Clean -> Audio SNR Blast -> Vision Frozen Stale -> Simultaneous degradation -> Recovery."""
    return [
        FaultSpec(
            modality=ModalityName.audio,
            fault_type=FaultType.SNR_DEGRADED,
            severity=0.85,
            start_step=45,
            end_step=159,
            post_recovery_bias=0.0,
        ),
        FaultSpec(
            modality=ModalityName.vision,
            fault_type=FaultType.FROZEN_STALE,
            severity=1.0,
            start_step=95,
            end_step=179,
            post_recovery_bias=0.0,
        ),
    ]


def scenario_silent_drift_and_contradiction() -> list[FaultSpec]:
    """Clean -> Proximity gradual Bias Drift -> IMU Contradiction Spike."""
    return [
        FaultSpec(
            modality=ModalityName.proximity_env,
            fault_type=FaultType.BIAS_DRIFT,
            severity=0.85,
            start_step=50,
            end_step=139,
            post_recovery_bias=0.0,
        ),
        FaultSpec(
            modality=ModalityName.vibration_imu,
            fault_type=FaultType.CONTRADICTION_SPIKE,
            severity=0.95,
            start_step=175,
            end_step=215,
            post_recovery_bias=0.0,
        ),
    ]
