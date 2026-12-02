"""Unit tests for unified SenseFusionPipeline and TAO Operational Gate."""

from __future__ import annotations

import numpy as np

from backend.core.config import ARTIFACTS_DIR, MODALITIES
from backend.core.contracts import (
    DataOrigin,
    DECFInferenceResult,
    FaultSpec,
    FaultType,
    ModalityName,
    OperationalGate,
    RecalibrationStage,
    SensorStatus,
)
from backend.core.fault_injector import ChaosFaultInjector, scenario_camera_occlusion_and_recovery
from backend.core.pipeline import SenseFusionPipeline
from backend.core.simulator import CoupledEnvironmentSimulator


def test_pipeline_clean_stream_and_json_contract() -> None:
    pipe = SenseFusionPipeline.from_artifacts(ARTIFACTS_DIR, device="cpu")
    sim = CoupledEnvironmentSimulator()
    frames = list(sim.stream_episode(length=30, seed=42))

    autonomous_count = 0
    for f in frames:
        res = pipe.process_frame(f)
        assert isinstance(res, DECFInferenceResult)
        assert np.isclose(sum(res.class_probabilities), 1.0, atol=1e-4)
        assert res.conformal_set_size == len(res.conformal_prediction_set) >= 1
        assert res.oracle_clean_features == f.oracle_clean_features
        # Verify JSON round-trip works cleanly
        DECFInferenceResult.model_validate_json(res.model_dump_json())
        if res.operational_gate == OperationalGate.AUTONOMOUS:
            autonomous_count += 1

    assert autonomous_count >= 20


def test_pipeline_all_missing_triggers_safe_defer_and_oracle_isolation() -> None:
    pipe = SenseFusionPipeline.from_artifacts(ARTIFACTS_DIR, device="cpu")
    sim = CoupledEnvironmentSimulator()
    specs = [
        FaultSpec(
            modality=ModalityName(m),
            fault_type=FaultType.HARD_DROPOUT,
            severity=1.0,
            start_step=5,
            end_step=12,
        )
        for m in MODALITIES
    ]
    inj = ChaosFaultInjector(specs)
    frames = list(inj.inject_stream(sim.stream_episode(length=15, seed=99)))

    for f in frames:
        f_no_oracle = f.model_copy(update={"oracle_clean_features": None})
        res = pipe.process_frame(f_no_oracle)
        if 5 <= f.step <= 12:
            assert res.operational_gate == OperationalGate.SAFE_DEFER
            assert res.modality_mask == [0, 0, 0, 0]
            assert res.epistemic_integrity == 0.0
            assert all(np.isclose(v, 1.0, atol=1e-4) for v in res.per_modality_vacuity.values())


def test_pipeline_camera_occlusion_recalibration_e2e() -> None:
    pipe = SenseFusionPipeline.from_artifacts(ARTIFACTS_DIR, device="cpu")
    sim = CoupledEnvironmentSimulator()
    inj = ChaosFaultInjector(scenario_camera_occlusion_and_recovery())
    frames = list(inj.inject_stream(sim.stream_episode(length=200, seed=105)))

    stages: list[RecalibrationStage] = []
    for f in frames:
        res = pipe.process_frame(f)
        vis = res.reconstructions["vision"]
        if not stages or stages[-1] != vis.recalibration_stage:
            stages.append(vis.recalibration_stage)
        if 65 <= f.step <= 145:
            assert vis.origin == DataOrigin.AI_INFERRED
            assert res.sensor_statuses["vision"] == SensorStatus.MISSING
            assert res.per_modality_vacuity["vision"] == 1.0

    assert RecalibrationStage.QUARANTINE in stages
    assert RecalibrationStage.BIAS_AUDIT in stages
    assert RecalibrationStage.TRUST_RAMP in stages
    assert stages[-1] == RecalibrationStage.NONE
