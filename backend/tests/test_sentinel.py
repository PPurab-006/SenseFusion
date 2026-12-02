"""Unit tests for the 5-Mode SensorHealthSentinel."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np

from backend.core.config import MODALITIES
from backend.core.contracts import FaultSpec, FaultType, ModalityName, SensorStatus
from backend.core.fault_injector import ChaosFaultInjector
from backend.core.sentinel import SensorHealthSentinel
from backend.core.simulator import CoupledEnvironmentSimulator


def _build_calibrated_sentinel() -> tuple[CoupledEnvironmentSimulator, SensorHealthSentinel]:
    sim = CoupledEnvironmentSimulator()
    splits = sim.generate_dataset_splits(save_stats=False)
    clean_eps = [
        {
            m: np.array([f.samples[m].values for f in sim.stream_episode(length=200, seed=5000 + s)])
            for m in MODALITIES
        }
        for s in range(5)
    ]
    sentinel = SensorHealthSentinel().fit(
        splits["train"]["X_raw_by_modality"],
        episode_sequences=clean_eps,
    )
    return sim, sentinel


def test_sentinel_save_load_and_oracle_isolation(tmp_path: Path) -> None:
    sim, sentinel = _build_calibrated_sentinel()
    cal_path = tmp_path / "sentinel_calibration.json"
    sentinel.save(cal_path)
    loaded = SensorHealthSentinel.load(cal_path)

    frames = list(sim.stream_episode(length=40, seed=55))
    for f in frames:
        out1 = sentinel.evaluate(f)
        f_no_oracle = f.model_copy(update={"oracle_clean_features": None})
        out2 = loaded.evaluate(f_no_oracle)
        assert out1.modality_mask == out2.modality_mask
        for m in MODALITIES:
            assert np.isclose(out1.reliability_weights[m], out2.reliability_weights[m], atol=1e-7)
            assert out1.reports[m].status == out2.reports[m].status


def test_sentinel_nan_and_inf_dropout_detection() -> None:
    sim, sentinel = _build_calibrated_sentinel()
    frames = list(sim.stream_episode(length=15, seed=77))

    # Inject NaN payload with available=True (worst-case sensor glitch)
    corrupted = frames[10].model_copy(deep=True)
    corrupted.samples["audio"].values = [0.1, float("nan"), 0.3, 0.4, 0.5, 0.6]
    for f in frames[:10]:
        sentinel.evaluate(f)
    out = sentinel.evaluate(corrupted)
    assert out.reports["audio"].status == SensorStatus.MISSING
    assert out.reports["audio"].detected_fault == FaultType.HARD_DROPOUT
    assert out.reports["audio"].reliability == 0.0
    assert out.modality_mask[1] == 0


def test_sentinel_5_mode_detection_latencies() -> None:
    sim, sentinel = _build_calibrated_sentinel()
    cases = [
        (FaultType.HARD_DROPOUT, 1.0, ModalityName.vision, 1),
        (FaultType.FROZEN_STALE, 1.0, ModalityName.vision, 4),
        (FaultType.SNR_DEGRADED, 0.8, ModalityName.audio, 3),
        (FaultType.CONTRADICTION_SPIKE, 0.9, ModalityName.vibration_imu, 2),
        (FaultType.BIAS_DRIFT, 0.8, ModalityName.proximity_env, 12),
    ]
    for ftype, sev, mod, max_latency in cases:
        sentinel.reset()
        inj = ChaosFaultInjector(
            [FaultSpec(modality=mod, fault_type=ftype, severity=sev, start_step=100, end_step=160)]
        )
        detected_step = None
        for f in inj.inject_stream(sim.stream_episode(length=300, seed=101)):
            out = sentinel.evaluate(f)
            if 100 <= f.step <= 160 and detected_step is None:
                rep = out.reports[mod.value]
                if rep.detected_fault == ftype:
                    detected_step = f.step - 100
        assert detected_step is not None, f"{ftype.value} was never detected"
        assert detected_step <= max_latency, f"{ftype.value} latency {detected_step} > {max_latency}"


def test_sentinel_contradiction_isolation_no_cross_blame() -> None:
    sim, sentinel = _build_calibrated_sentinel()
    inj = ChaosFaultInjector(
        [
            FaultSpec(
                modality=ModalityName.vibration_imu,
                fault_type=FaultType.CONTRADICTION_SPIKE,
                severity=0.9,
                start_step=80,
                end_step=110,
            )
        ]
    )
    for f in inj.inject_stream(sim.stream_episode(length=150, seed=404)):
        out = sentinel.evaluate(f)
        if 80 <= f.step <= 110:
            for healthy in ("vision", "audio", "proximity_env"):
                assert out.reports[healthy].status == SensorStatus.OBSERVED


def test_sentinel_dual_health_sharp_switches_false_positive_rate() -> None:
    sim, sentinel = _build_calibrated_sentinel()
    frames = list(sim.stream_episode(length=500, seed=202, scenario_name="sharp_switches"))
    switches = sum(
        1 for i in range(1, len(frames)) if frames[i].true_label != frames[i - 1].true_label
    )
    assert switches >= 15

    false_positives = 0
    latencies_ms = []
    for f in frames:
        t0 = time.perf_counter()
        out = sentinel.evaluate(f)
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        for m in MODALITIES:
            if out.reports[m].status != SensorStatus.OBSERVED or out.reports[m].detected_fault != FaultType.NONE:
                false_positives += 1

    fp_rate = false_positives / (len(frames) * len(MODALITIES))
    p95_ms = float(np.percentile(latencies_ms, 95))
    assert fp_rate < 0.02, f"False positive rate {fp_rate:.4f} >= 0.02"
    assert p95_ms < 5.0, f"p95 latency {p95_ms:.3f} ms >= 5.0 ms"


def test_sentinel_multi_fault_isolation() -> None:
    sim, sentinel = _build_calibrated_sentinel()
    inj = ChaosFaultInjector(
        [
            FaultSpec(
                modality=ModalityName.vision,
                fault_type=FaultType.HARD_DROPOUT,
                severity=1.0,
                start_step=60,
                end_step=200,
            ),
            FaultSpec(
                modality=ModalityName.audio,
                fault_type=FaultType.SNR_DEGRADED,
                severity=0.85,
                start_step=80,
                end_step=180,
            ),
        ]
    )
    for f in inj.inject_stream(sim.stream_episode(length=220, seed=303)):
        out = sentinel.evaluate(f)
        if 80 <= f.step <= 180:
            assert out.reports["vision"].status == SensorStatus.MISSING
            assert out.reports["audio"].status in (SensorStatus.DEGRADED, SensorStatus.MISSING)
            assert out.reports["vibration_imu"].status == SensorStatus.OBSERVED
            assert out.reports["vibration_imu"].reliability >= 0.80
            assert out.reports["proximity_env"].status == SensorStatus.OBSERVED
            assert out.reports["proximity_env"].reliability >= 0.80
