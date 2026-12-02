"""Unit tests for ChaosFaultInjector and canonical fault scenarios."""

from __future__ import annotations

import numpy as np

from backend.core.config import MODALITIES
from backend.core.contracts import FaultSpec, FaultType, ModalityName
from backend.core.fault_injector import (
    ChaosFaultInjector,
    scenario_camera_occlusion_and_recovery,
    scenario_multi_degradation_cascade,
    scenario_silent_drift_and_contradiction,
)
from backend.core.simulator import CoupledEnvironmentSimulator


def test_hard_dropout_and_nan_option_preserve_oracle() -> None:
    sim = CoupledEnvironmentSimulator()
    frames = list(sim.stream_episode(length=40, seed=11))
    spec = FaultSpec(
        modality=ModalityName.vision,
        fault_type=FaultType.HARD_DROPOUT,
        severity=1.0,
        start_step=10,
        end_step=20,
    )

    inj = ChaosFaultInjector([spec])
    out = list(inj.inject_stream(frames))
    for f_clean, f_corr in zip(frames, out):
        assert f_corr.oracle_clean_features == f_clean.oracle_clean_features
        if 10 <= f_corr.step <= 20:
            assert not f_corr.samples["vision"].available
            assert f_corr.samples["vision"].values is None
            for om in ("audio", "vibration_imu", "proximity_env"):
                assert f_corr.samples[om].available
        else:
            assert f_corr.samples["vision"].available

    inj_nan = ChaosFaultInjector([spec], dropout_nan_payload=True)
    out_nan = list(inj_nan.inject_stream(frames))
    assert out_nan[12].samples["vision"].available is False
    assert np.all(np.isnan(out_nan[12].samples["vision"].values))


def test_frozen_stale_latches_and_recovers() -> None:
    sim = CoupledEnvironmentSimulator()
    frames = list(sim.stream_episode(length=40, seed=12))
    spec = FaultSpec(
        modality=ModalityName.audio,
        fault_type=FaultType.FROZEN_STALE,
        severity=1.0,
        start_step=10,
        end_step=20,
    )
    inj = ChaosFaultInjector([spec])
    out = list(inj.inject_stream(frames))

    latched = np.array(out[9].samples["audio"].values)
    for step in range(10, 21):
        diff = np.max(np.abs(np.array(out[step].samples["audio"].values) - latched))
        assert diff <= 1.5e-6
    # Recovers cleanly at step 21
    assert np.allclose(out[21].samples["audio"].values, frames[21].samples["audio"].values)


def test_bias_drift_and_post_recovery_bias() -> None:
    sim = CoupledEnvironmentSimulator()
    frames = list(sim.stream_episode(length=60, seed=13))
    spec = FaultSpec(
        modality=ModalityName.proximity_env,
        fault_type=FaultType.BIAS_DRIFT,
        severity=0.8,
        start_step=10,
        end_step=25,
        post_recovery_bias=0.75,
    )
    inj = ChaosFaultInjector([spec])
    out = list(inj.inject_stream(frames))

    deltas = [
        np.mean(
            np.array(out[s].samples["proximity_env"].values)
            - np.array(frames[s].samples["proximity_env"].values)
        )
        for s in range(10, 26)
    ]
    assert deltas[-1] > deltas[0] > 0.0

    # Post recovery bias persists after end_step
    post_diff = np.array(out[35].samples["proximity_env"].values) - np.array(
        frames[35].samples["proximity_env"].values
    )
    assert np.all(post_diff > 0.0)


def test_snr_degraded_and_contradiction_spike() -> None:
    sim = CoupledEnvironmentSimulator()
    frames = list(sim.stream_episode(length=50, seed=14))
    specs = [
        FaultSpec(
            modality=ModalityName.vision,
            fault_type=FaultType.SNR_DEGRADED,
            severity=0.9,
            start_step=10,
            end_step=20,
        ),
        FaultSpec(
            modality=ModalityName.vibration_imu,
            fault_type=FaultType.CONTRADICTION_SPIKE,
            severity=0.9,
            start_step=30,
            end_step=40,
        ),
    ]
    inj = ChaosFaultInjector(specs)
    out = list(inj.inject_stream(frames))

    # Vision luminance_mean (idx 2) attenuated during SNR occlusion
    clean_lum = np.mean([frames[s].samples["vision"].values[2] for s in range(10, 21)])
    corr_lum = np.mean([out[s].samples["vision"].values[2] for s in range(10, 21)])
    assert corr_lum < clean_lum

    # Contradiction spike alters IMU substantially while other 3 stay clean
    imu_diff = np.linalg.norm(
        np.array(out[35].samples["vibration_imu"].values)
        - np.array(frames[35].samples["vibration_imu"].values)
    )
    assert imu_diff > 1.0
    for m in ("vision", "audio", "proximity_env"):
        assert np.allclose(out[35].samples[m].values, frames[35].samples[m].values)


def test_canonical_scenarios_run_cleanly() -> None:
    sim = CoupledEnvironmentSimulator()
    for builder in (
        scenario_camera_occlusion_and_recovery,
        scenario_multi_degradation_cascade,
        scenario_silent_drift_and_contradiction,
    ):
        specs = builder()
        inj = ChaosFaultInjector(specs)
        frames = list(inj.inject_stream(sim.stream_episode(length=260, seed=99)))
        assert len(frames) == 260
        for f in frames:
            assert set(f.samples.keys()) == set(MODALITIES)
            assert f.oracle_clean_features is not None
