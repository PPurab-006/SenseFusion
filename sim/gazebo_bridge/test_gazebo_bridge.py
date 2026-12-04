"""Unit and end-to-end FastAPI integration tests for SenseFusion Gazebo bridge."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.core.config import ARTIFACTS_DIR
from sim.gazebo_bridge.bridge_node import MockGazeboWorldGenerator, SenseFusionBridgeRunner
from sim.gazebo_bridge.fault_injector import BridgeFaultInjector
from sim.gazebo_bridge.features import (
    GazeboFeatureExtractor,
    HoverAnchorCalibrator,
    MODALITIES,
    SYNTHETIC_AUDIO_TAG,
)


class _TestClientPoster:
    """In-process FastAPI TestClient adapter implementing SenseFusionHttpPoster interface."""

    def __init__(self, client: TestClient) -> None:
        self.client = client
        self.endpoint = "/api/live/ingest"

    def switch_to_live_edge(self) -> bool:
        r1 = self.client.post("/api/stream/control", json={"action": "set_mode", "mode": "LIVE_EDGE"})
        r2 = self.client.post("/api/live/reset-calibration")
        return r1.status_code == 200 and r2.status_code == 200

    def ingest(self, payload: dict) -> tuple[int, dict]:
        r = self.client.post(self.endpoint, json=payload)
        return r.status_code, r.json() if r.status_code == 200 else {}


def test_feature_extraction_shapes_nan_safety_and_hover_scaling() -> None:
    ext = GazeboFeatureExtractor(nominal_dt=0.1)
    cal = HoverAnchorCalibrator(anchor_frames=20)
    mock = MockGazeboWorldGenerator(seed=42)

    # First inject NaN / Inf edge cases into IMU and LaserScan to verify finite sanitization
    nan_img = SimpleNamespace(width=80, height=60, encoding="rgb8", data=np.full((60, 80, 3), 140, dtype=np.uint8).tobytes())
    nan_imu = SimpleNamespace(
        linear_acceleration=SimpleNamespace(x=float("nan"), y=0.2, z=float("inf")),
        angular_velocity=SimpleNamespace(x=0.0, y=float("-inf"), z=0.1),
    )
    nan_scan = SimpleNamespace(ranges=[float("nan"), float("inf"), 5.5, 6.2], range_min=0.2, range_max=15.0)
    raw_nan = ext.extract_frame(nan_img, nan_imu, nan_scan, None, step=0)
    assert raw_nan.audio_source_tag == SYNTHETIC_AUDIO_TAG
    for vec in (raw_nan.vision, raw_nan.audio, raw_nan.vibration_imu, raw_nan.proximity_env):
        assert len(vec) == 6
        assert all(math.isfinite(x) for x in vec)

    # Run 20+ mock frames to complete HoverAnchorCalibrator and confirm scaling stays near dataset_stats.json
    scaled = None
    for step in range(25):
        msgs = mock.next_messages()
        raw = ext.extract_frame(msgs["image"], msgs["imu"], msgs["scan"], msgs["odom"], step=step)
        assert not raw.camera_blackout
        scaled = cal.observe_and_scale(raw)

    assert cal.is_calibrated
    assert cal.progress == 1.0
    assert scaled is not None
    for m in MODALITIES:
        arr = np.asarray(scaled[m], dtype=np.float64)
        assert arr.shape == (6,)
        assert np.all(np.isfinite(arr))
        z = np.abs(arr - cal.nominal_center[m]) / cal.target_std[m]
        assert float(np.max(z)) < 1.5, f"{m} scaled z-score out of healthy hover bounds: {z}"

    # Verify pitch-black frame triggers camera_blackout flag
    dark_img = SimpleNamespace(width=80, height=60, encoding="rgb8", data=np.zeros((60, 80, 3), dtype=np.uint8).tobytes())
    _, is_blackout = ext.extract_vision(dark_img)
    assert is_blackout is True


def test_fault_injector_modes_and_scripted_choreography() -> None:
    inj = BridgeFaultInjector()
    base = {
        "vision": [2.5, 0.5, 0.57, 0.24, 0.4, 3.6],
        "audio": [68.8, 0.57, 0.46, 0.35, 1738.0, 0.21],
        "vibration_imu": [10.6, 1.9, 0.48, 0.39, 1.97, 0.12],
        "proximity_env": [6.4, 2.5, 0.52, 24.0, 0.18, 0.51],
    }

    # 1: Vision Blackout
    inj.apply_key("1")
    out_blk = inj.apply(base)
    assert out_blk.camera_occluded_hint is True
    assert out_blk.vision == [0.0] * 6

    # 4: Vision Recovery +1.5σ Bias
    inj.apply_key("4")
    out_bias = inj.apply(base)
    assert out_bias.camera_occluded_hint is False
    assert np.mean(np.asarray(out_bias.vision) - np.asarray(base["vision"])) > 0.2

    # 2: IMU Freeze latches identical vector across ticks even if base moves
    inj.apply_key("0")
    inj.apply_key("2")
    r_imu1 = inj.apply(base)
    moved_base = {**base, "vibration_imu": [12.0, 2.5, 0.8, 0.7, 2.3, 0.3]}
    r_imu2 = inj.apply(moved_base)
    assert r_imu1.vibration_imu == r_imu2.vibration_imu

    # 3: IMU Broadband Noise injects high-magnitude perturbation
    inj.apply_key("3")
    r_noise = inj.apply(base)
    assert float(np.linalg.norm(np.asarray(r_noise.vibration_imu) - np.asarray(base["vibration_imu"]))) > 1.5

    # 6: Rotor Audio Mute sets audio=None
    inj.apply_key("6")
    r_mute = inj.apply(base)
    assert r_mute.audio is None

    # Scripted 45s demo phases
    inj.set_scripted_time(5.0)
    assert inj.active_faults_summary() == {}
    inj.set_scripted_time(15.0)
    assert inj.active_faults_summary().get("vision") == "BLACKOUT"
    assert inj.active_faults_summary().get("proximity_env") == "LIDAR_NOISE"
    inj.set_scripted_time(26.0)
    assert "RECOVER_BIAS" in inj.active_faults_summary().get("vision", "")
    inj.set_scripted_time(38.0)
    assert inj.active_faults_summary() == {}


def test_e2e_mock_gazebo_to_fastapi_observed_and_vision_blackout() -> None:
    drone_art_dir = Path(__file__).resolve().parent / "artifacts_drone"
    app = create_app(artifacts_dir=drone_art_dir)
    with TestClient(app) as client:
        poster = _TestClientPoster(client)
        assert poster.switch_to_live_edge()

        mock = MockGazeboWorldGenerator(seed=99)
        inj = BridgeFaultInjector()
        runner = SenseFusionBridgeRunner(
            poster=poster,  # type: ignore[arg-type]
            calibrator=HoverAnchorCalibrator(anchor_frames=20),
            injector=inj,
            rate_hz=10.0,
        )

        # 1. Run 25 healthy Gazebo mock frames (20 hover-anchor + 5 live anchored)
        last_resp: dict = {}
        for i in range(25):
            msgs = mock.next_messages()
            runner.update_image(msgs["image"])
            runner.update_imu(msgs["imu"])
            runner.update_scan(msgs["scan"])
            runner.update_odom(msgs["odom"])
            res = runner.tick_once(now_s=i * 0.1)
            assert res is not None
            code, _, last_resp = res
            assert code == 200

        inf_ok = last_resp["inference"]
        assert runner.calibrator.is_calibrated
        assert inf_ok["sensor_statuses"]["vision"] == "OBSERVED"
        assert inf_ok["reliability_weights"]["vision"] >= 0.85

        # 2. Trigger key '1' (Vision Blackout) and confirm Vision flips to AI_INFERRED with vacuity >= 0.9
        inj.apply_key("1")
        for j in range(5):
            msgs = mock.next_messages()
            runner.update_image(msgs["image"])
            runner.update_imu(msgs["imu"])
            runner.update_scan(msgs["scan"])
            runner.update_odom(msgs["odom"])
            res = runner.tick_once(now_s=(25 + j) * 0.1)
            assert res is not None
            code, _, last_resp = res
            assert code == 200

        inf_blk = last_resp["inference"]
        assert inf_blk["reconstructions"]["vision"]["origin"] == "AI_INFERRED"
        assert inf_blk["per_modality_vacuity"]["vision"] >= 0.9


from sim.gazebo_bridge.pilot import DRONE_CLASS_NAMES


def test_rate_conflict_detector_flags_dual_live_edge_stream() -> None:
    class _FakeConflictPoster:
        endpoint = "/api/live/ingest"

        def __init__(self, fps_val: float) -> None:
            self.fps_val = fps_val

        def ingest(self, payload: dict) -> tuple[int, dict]:
            return 200, {"stream_state": {"fps_actual": self.fps_val}, "inference": {}}

    mock = MockGazeboWorldGenerator(seed=7)

    # Normal 10 Hz backend never trips rate conflict
    clean_poster = _FakeConflictPoster(10.0)
    clean_runner = SenseFusionBridgeRunner(poster=clean_poster, rate_hz=10.0)  # type: ignore[arg-type]
    for i in range(5):
        m = mock.next_messages()
        clean_runner.update_image(m["image"])
        clean_runner.update_imu(m["imu"])
        clean_runner.update_scan(m["scan"])
        clean_runner.update_odom(m["odom"])
        clean_runner.tick_once(now_s=i * 0.1)
    assert clean_runner.rate_conflict_detected is False

    # Dual 20 Hz interleaved backend trips conflict after 3 sustained ticks
    conflict_poster = _FakeConflictPoster(20.0)
    conflict_runner = SenseFusionBridgeRunner(poster=conflict_poster, rate_hz=10.0)  # type: ignore[arg-type]
    for i in range(4):
        m = mock.next_messages()
        conflict_runner.update_image(m["image"])
        conflict_runner.update_imu(m["imu"])
        conflict_runner.update_scan(m["scan"])
        conflict_runner.update_odom(m["odom"])
        conflict_runner.tick_once(now_s=i * 0.1)
    assert conflict_runner.rate_conflict_detected is True


def test_drone_artifacts_override_and_gazebo_source_deduplication(monkeypatch) -> None:
    drone_art_dir = Path(__file__).resolve().parent / "artifacts_drone"
    assert (drone_art_dir / "decf_model.pt").exists()
    assert (drone_art_dir / "domain_metadata.json").exists()

    monkeypatch.setenv("SENSEFUSION_ARTIFACTS_DIR", str(drone_art_dir))
    app = create_app(artifacts_dir=drone_art_dir)
    with TestClient(app) as client:
        # 1. Confirm DRONE_GAZEBO domain metadata is active cleanly
        st_resp = client.get("/api/stream/state")
        assert st_resp.status_code == 200
        st0 = st_resp.json()["stream_state"]
        assert st0["active_model_domain"] == "DRONE_GAZEBO"
        assert st0["class_names"] == DRONE_CLASS_NAMES
        assert st0["coverage_floor_pct"] > 80.0
        assert st0["coverage_nominal_pct"] == 90.0

        # 2. Post Gazebo packet and verify interfering webcam WS packet is deduplicated cleanly
        gz_payload = {
            "vision": [2.2, 0.35, 0.42, 0.30, 0.35, 3.8],
            "audio": [68.5, 0.52, 0.42, 0.30, 1700.0, 0.21],
            "vibration_imu": [9.95, 0.65, 0.22, 0.18, 0.9, 0.12],
            "proximity_env": [5.8, 0.15, 1.4, 23.6, 0.12, 0.10],
            "camera_occluded_hint": False,
            "source_id": "gazebo_x500",
            "source_label": "GAZEBO X500 (ROS 2)",
            "modality_origins": {
                "vision": "GAZEBO CAMERA",
                "audio": "SYNTHETIC ROTOR PROXY",
                "imu": "GAZEBO IMU",
                "proximity": "GAZEBO LIDAR",
            },
            "passthrough_raw": True,
        }
        r1 = client.post("/api/live/ingest", json=gz_payload)
        assert r1.status_code == 200
        p1 = r1.json()
        assert p1["stream_state"]["active_source"] == "gazebo_x500"
        assert p1["stream_state"]["source_label"] == "GAZEBO X500 (ROS 2)"
        assert p1["stream_state"]["modality_origins"]["proximity_env"] == "GAZEBO LIDAR"
        assert p1["inference"]["predicted_label"] in DRONE_CLASS_NAMES

        # Competing browser WS packet sent immediately should be dropped without incrementing step
        step_before = p1["stream_state"]["step"]
        with client.websocket_connect("/ws/stream") as ws:
            ws.send_json(
                {
                    "type": "live_input",
                    "payload": {
                        "vision": None,
                        "audio": None,
                        "camera_occluded_hint": False,
                        "source_id": "webcam_mic",
                    },
                }
            )
            r_check = client.get("/api/stream/state")
            assert r_check.json()["stream_state"]["step"] == step_before
            assert r_check.json()["stream_state"]["active_source"] == "gazebo_x500"

        # 3. Verify browser Chaos Deck Kill & Clear All apply cleanly onto live Gazebo stream
        r_kill = client.post("/api/faults/inject", json={"modality": "vision", "fault_type": "HARD_DROPOUT", "severity": 1.0})
        assert r_kill.status_code == 200
        r_killed_frame = client.post("/api/live/ingest", json=gz_payload)
        assert r_killed_frame.status_code == 200
        inf_k = r_killed_frame.json()["inference"]
        assert inf_k["reconstructions"]["vision"]["origin"] == "AI_INFERRED"
        assert inf_k["sensor_statuses"]["vision"] == "MISSING"

        r_clr = client.post("/api/faults/clear-all")
        assert r_clr.status_code == 200
        r_restored = client.post("/api/live/ingest", json=gz_payload)
        assert r_restored.status_code == 200
        assert r_restored.json()["inference"]["reconstructions"]["vision"]["origin"] != "AI_INFERRED" or r_restored.json()["inference"]["sensor_statuses"]["vision"] == "RECALIBRATING"
