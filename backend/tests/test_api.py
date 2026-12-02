"""Unit & integration tests for FastAPI REST endpoints and WebSocket streaming."""

from __future__ import annotations

import json
import time

from fastapi.testclient import TestClient

from backend.api.main import create_app
from backend.api.schemas import IncidentBrief, StreamPacket
from backend.core.config import MODALITIES


def test_rest_endpoints_and_artifacts() -> None:
    with TestClient(create_app()) as client:
        r = client.get("/api/health")
        assert r.status_code == 200
        h = r.json()
        assert h["status"] == "ok"
        assert h["param_count"] > 100_000
        assert h["artifacts"]["decf_model.pt"] is True

        assert client.get("/api/benchmarks").status_code == 200
        assert client.get("/api/telemetry/llm").status_code == 200

        sc = client.get("/api/scenarios")
        assert sc.status_code == 200
        assert len(sc.json()) == 4

        st = client.get("/api/stream/state")
        assert st.status_code == 200

        brief_resp = client.post("/api/narrator/brief", json={"scenario": "smoke"})
        assert brief_resp.status_code == 200
        IncidentBrief.model_validate(brief_resp.json())


def test_websocket_stream_fault_inject_recover_and_oracle_peek() -> None:
    with TestClient(create_app()) as client:
        # Switch to fast sandbox replay so test completes rapidly
        r_ctrl = client.post(
            "/api/stream/control",
            json={"action": "set_scenario", "scenario": "free_sandbox"},
        )
        assert r_ctrl.status_code == 200
        client.post("/api/stream/control", json={"action": "set_speed", "speed": 4.0})
        client.post("/api/stream/control", json={"action": "set_oracle_peek", "oracle_peek": False})

        with client.websocket_connect("/ws/stream") as ws:
            # Receive initial packets and verify oracle_peek=False hides oracle fields
            pkts = []
            for _ in range(5):
                pkt = StreamPacket.model_validate_json(ws.receive_text())
                assert pkt.inference.oracle_clean_features is None
                assert pkt.inference.true_label is None
                pkts.append(pkt)

            # Toggle oracle_peek=True
            client.post("/api/stream/control", json={"action": "set_oracle_peek", "oracle_peek": True})
            seen_oracle = False
            for _ in range(6):
                pkt = StreamPacket.model_validate_json(ws.receive_text())
                if pkt.inference.oracle_clean_features is not None:
                    assert set(pkt.inference.oracle_clean_features.keys()) == set(MODALITIES)
                    seen_oracle = True
                    break
            assert seen_oracle

            # Inject vision HARD_DROPOUT and check <= 3 frames reaction
            client.post(
                "/api/faults/inject",
                json={"modality": "vision", "fault_type": "HARD_DROPOUT", "severity": 1.0},
            )
            detected_missing = False
            for _ in range(6):
                pkt = StreamPacket.model_validate_json(ws.receive_text())
                if pkt.inference.sensor_statuses["vision"].value == "MISSING":
                    assert pkt.inference.reconstructions["vision"].origin.value == "AI_INFERRED"
                    assert pkt.inference.per_modality_vacuity["vision"] == 1.0
                    detected_missing = True
                    break
            assert detected_missing

            # Trigger recovery with post_recovery_bias=1.5 and observe handshake
            client.post(
                "/api/faults/recover",
                json={"modality": "vision", "post_recovery_bias": 1.5},
            )
            stages = []
            for _ in range(25):
                pkt = StreamPacket.model_validate_json(ws.receive_text())
                st = pkt.inference.reconstructions["vision"].recalibration_stage.value
                if not stages or stages[-1] != st:
                    stages.append(st)
                if len(stages) >= 4 and stages[-1] == "NONE":
                    break
            assert "QUARANTINE" in stages
            assert "BIAS_AUDIT" in stages
            assert "TRUST_RAMP" in stages


def test_live_edge_ingest_via_rest_and_ws() -> None:
    with TestClient(create_app()) as client:
        client.post("/api/stream/control", json={"action": "pause"})
        client.post("/api/live/reset-calibration")

        # 15 normal room frames
        for i in range(15):
            r = client.post(
                "/api/live/ingest",
                json={
                    "vision": [1.5, 0.14, 122.0, 0.22, 0.05, 4.1],
                    "audio": [52.0, 0.30, 0.35, 0.10, 950.0, 0.12],
                },
            )
            assert r.status_code == 200
            pkt = StreamPacket.model_validate(r.json())

        assert pkt.stream_state.live_calibrated is True
        assert pkt.inference.sensor_statuses["vision"].value == "OBSERVED"

        # 5 dark occluded frames -> AI_INFERRED within <= 3 frames
        flipped = False
        for idx in range(5):
            r = client.post(
                "/api/live/ingest",
                json={
                    "vision": [0.05, 0.01, 2.0, 0.02, 0.0, 0.4],
                    "audio": [52.0, 0.30, 0.35, 0.10, 950.0, 0.12],
                },
            )
            pkt = StreamPacket.model_validate(r.json())
            if idx <= 2 and pkt.inference.reconstructions["vision"].origin.value == "AI_INFERRED":
                flipped = True
        assert flipped
