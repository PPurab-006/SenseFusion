"""Unit tests for LiveEdgeAdapter and OpenCV vision feature extractor."""

from __future__ import annotations

import numpy as np

from backend.core.config import ARTIFACTS_DIR, MODALITIES
from backend.core.contracts import DataOrigin, FaultType, OperationalGate, SensorStatus
from backend.core.live_adapter import LiveEdgeAdapter, extract_vision_features_from_image
from backend.core.pipeline import SenseFusionPipeline


def test_opencv_vision_feature_extractor() -> None:
    rng = np.random.default_rng(10)
    frame1 = rng.integers(60, 180, size=(240, 320, 3), dtype=np.uint8)
    frame2 = np.roll(frame1, shift=4, axis=1)

    feats1, gray1 = extract_vision_features_from_image(frame1, prev_gray=None)
    feats2, _ = extract_vision_features_from_image(frame2, prev_gray=gray1)

    assert len(feats1) == 6
    assert len(feats2) == 6
    assert feats1[0] == 0.0  # first frame has no prior flow
    assert feats2[0] > 0.0   # shifted frame has optical flow
    assert feats2[2] > 50.0  # luminance mean
    assert feats2[5] > 1.0   # scene entropy


def test_live_adapter_calibration_and_occlusion_detection() -> None:
    adapter = LiveEdgeAdapter(baseline_frames=15, stats_path=ARTIFACTS_DIR / "dataset_stats.json")
    pipe = SenseFusionPipeline.from_artifacts(ARTIFACTS_DIR, device="cpu")
    rng = np.random.default_rng(42)

    assert not adapter.is_calibrated
    assert adapter.calibration_progress == 0.0

    # 1. Feed 15 normal room baseline frames
    for i in range(15):
        vis = [1.5 + rng.normal(0, 0.2), 0.14 + rng.normal(0, 0.01), 125.0 + rng.normal(0, 2.0), 0.22, 0.05, 4.1]
        aud = [52.0 + rng.normal(0, 1.0), 0.30, 0.35, 0.10, 950.0, 0.12]
        frame = adapter.adapt(vision=vis, audio=aud)
        res = pipe.process_frame(frame)
        assert res.sensor_statuses["vision"] == SensorStatus.OBSERVED

    assert adapter.is_calibrated
    assert adapter.calibration_progress == 1.0

    # Verify nominal room frame stays AUTONOMOUS and OBSERVED
    vis_ok = [1.6, 0.14, 124.0, 0.22, 0.05, 4.1]
    aud_ok = [52.5, 0.31, 0.35, 0.10, 960.0, 0.12]
    res_ok = pipe.process_frame(adapter.adapt(vision=vis_ok, audio=aud_ok))
    assert res_ok.operational_gate == OperationalGate.AUTONOMOUS
    assert all(res_ok.reliability_weights[m] >= 0.85 for m in MODALITIES)

    # 2. Feed 6 occluded dark/flat frames -> vision flips to AI_INFERRED within <= 3 frames
    flipped_step = None
    for idx in range(6):
        vis_dark = [0.05, 0.01, 2.0, 0.02, 0.0, 0.4]
        res_dark = pipe.process_frame(adapter.adapt(vision=vis_dark, audio=aud_ok))
        if flipped_step is None and res_dark.reconstructions["vision"].origin == DataOrigin.AI_INFERRED:
            flipped_step = idx
        if idx >= 2:
            for surv in ("audio", "vibration_imu", "proximity_env"):
                assert res_dark.sensor_statuses[surv] == SensorStatus.OBSERVED

    assert flipped_step is not None and flipped_step <= 3

    # 3. Mute audio -> HARD_DROPOUT
    res_mute = pipe.process_frame(adapter.adapt(vision=vis_ok, audio=None))
    assert res_mute.detected_faults["audio"] == FaultType.HARD_DROPOUT
    assert res_mute.reconstructions["audio"].origin == DataOrigin.AI_INFERRED


def test_live_adapter_voice_band_deadzone_allows_normal_speech() -> None:
    adapter = LiveEdgeAdapter(baseline_frames=15, stats_path=ARTIFACTS_DIR / "dataset_stats.json")
    pipe = SenseFusionPipeline.from_artifacts(ARTIFACTS_DIR, device="cpu")
    rng = np.random.default_rng(123)

    # 15 quiet-room baseline frames (~46 dB)
    vis_ok = [1.5, 0.14, 124.0, 0.22, 0.05, 4.1]
    for _ in range(15):
        aud_quiet = [46.0 + rng.normal(0, 0.4), 0.28, 0.30, 0.08, 650.0, 0.09]
        pipe.process_frame(adapter.adapt(vision=vis_ok, audio=aud_quiet))

    assert adapter.is_calibrated

    # Simulate normal speaking bursts (+14 to +20 dB, elevated mid_speech_energy)
    for step in range(25):
        speaking = (step % 4) in (1, 2)
        aud_speech = [
            (63.0 if speaking else 47.0) + rng.normal(0, 1.0),
            0.25,
            0.55 if speaking else 0.30,
            0.10,
            1150.0 if speaking else 680.0,
            0.14 if speaking else 0.09,
        ]
        res = pipe.process_frame(adapter.adapt(vision=vis_ok, audio=aud_speech))
        assert res.sensor_statuses["audio"] == SensorStatus.OBSERVED
        assert res.reliability_weights["audio"] >= 0.85

    # Sustained harsh clipping / static still triggers fault cleanly
    flagged = False
    for _ in range(5):
        aud_static = [84.0, 0.33, 0.20, 0.55, 3400.0, 0.46]
        res_st = pipe.process_frame(adapter.adapt(vision=vis_ok, audio=aud_static))
        if res_st.sensor_statuses["audio"] in (SensorStatus.DEGRADED, SensorStatus.MISSING):
            flagged = True
    assert flagged

    # Muted mic -> HARD_DROPOUT & AI_INFERRED
    res_mute = pipe.process_frame(adapter.adapt(vision=vis_ok, audio=None))
    assert res_mute.detected_faults["audio"] == FaultType.HARD_DROPOUT
    assert res_mute.reconstructions["audio"].origin == DataOrigin.AI_INFERRED
