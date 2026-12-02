"""End-to-end Batch 3 Gate 3 verification suite (live Uvicorn + HTTP + WebSocket)."""

from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import time
from pathlib import Path

import httpx
import numpy as np
import websockets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.schemas import IncidentBrief, StreamPacket  # noqa: E402
from backend.core.config import ARTIFACTS_DIR, MODALITIES  # noqa: E402
from backend.core.narrator import run_narrator_scenarios  # noqa: E402


async def _run_live_server_checks(base_http: str, base_ws: str) -> list[tuple[str, str, bool]]:
    checks: list[tuple[str, str, bool]] = []

    async with httpx.AsyncClient(base_url=base_http, timeout=10.0) as client:
        # 1. REST Contract & Artifacts Gate
        h = await client.get("/api/health")
        b = await client.get("/api/benchmarks")
        s = await client.get("/api/scenarios")
        t = await client.get("/api/telemetry/llm")
        rest_ok = (
            h.status_code == 200
            and b.status_code == 200
            and s.status_code == 200
            and t.status_code == 200
            and len(s.json()) == 4
            and h.json()["status"] == "ok"
        )
        checks.append(
            (
                "REST Contract & Artifacts Gate",
                f"health/bench/scen/telem HTTP 200, scenarios={len(s.json())}",
                rest_ok,
            )
        )

        # Configure free_sandbox at 1.0x (10 Hz) with oracle_peek=False
        await client.post("/api/stream/control", json={"action": "set_scenario", "scenario": "free_sandbox"})
        await client.post("/api/stream/control", json={"action": "set_speed", "speed": 1.0})
        await client.post("/api/stream/control", json={"action": "set_oracle_peek", "oracle_peek": False})
        await client.post("/api/stream/control", json={"action": "start"})

        # 2. Real-Time WebSocket Streaming & Latency Gate (>= 25 frames at 1.0x >= 8.5 Hz)
        async with websockets.connect(f"{base_ws}/ws/stream") as ws:
            pkts: list[StreamPacket] = []
            t_start = time.perf_counter()
            while len(pkts) < 28:
                raw = await asyncio.wait_for(ws.recv(), timeout=5.0)
                pkt = StreamPacket.model_validate_json(raw)
                pkts.append(pkt)
            elapsed = time.perf_counter() - t_start
            hz = (len(pkts) - 1) / max(elapsed, 1e-6)
            p95_lat = float(np.percentile([p.inference.inference_latency_ms for p in pkts], 95))
            peek_off_ok = all(p.inference.oracle_clean_features is None for p in pkts)

            checks.append(
                (
                    "WS 10 Hz Throughput & Latency Gate",
                    f"rate={hz:.2f} Hz (>=8.5), p95={p95_lat:.2f} ms (<15.0)",
                    hz >= 8.5 and p95_lat < 15.0,
                )
            )

            # 3. Live Fault Injection Gate (vision HARD_DROPOUT within <= 3 frames)
            inj_res = await client.post(
                "/api/faults/inject",
                json={"modality": "vision", "fault_type": "HARD_DROPOUT", "severity": 1.0},
            )
            assert inj_res.status_code == 200
            inj_step = inj_res.json()["fault"]["start_step"]

            fault_lat = None
            fault_isolated = False
            for _ in range(10):
                raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                pkt = StreamPacket.model_validate_json(raw)
                inf = pkt.inference
                if inf.step >= inj_step and inf.sensor_statuses["vision"].value == "MISSING":
                    fault_lat = inf.step - inj_step
                    fault_isolated = (
                        inf.reconstructions["vision"].origin.value == "AI_INFERRED"
                        and abs(inf.per_modality_vacuity["vision"] - 1.0) < 1e-4
                    )
                    break

            checks.append(
                (
                    "Live Fault Injection Gate",
                    f"detected_latency={fault_lat} frames (<=3), AI_INFERRED & u=1.0: {fault_isolated}",
                    fault_lat is not None and fault_lat <= 3 and fault_isolated,
                )
            )

            # 4. Live Recalibration Recovery Gate (post_recovery_bias=1.5)
            rec_res = await client.post(
                "/api/faults/recover",
                json={"modality": "vision", "post_recovery_bias": 1.5},
            )
            assert rec_res.status_code == 200

            stages: list[str] = []
            recal_events: list[str] = []
            for _ in range(30):
                raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                pkt = StreamPacket.model_validate_json(raw)
                st = pkt.inference.reconstructions["vision"].recalibration_stage.value
                if not stages or stages[-1] != st:
                    stages.append(st)
                for ev in pkt.new_events:
                    if ev.category == "recalibration_stage":
                        recal_events.append(ev.message)
                if "TRUST_RAMP" in stages and stages[-1] == "NONE":
                    break

            recal_ok = (
                "QUARANTINE" in stages
                and "BIAS_AUDIT" in stages
                and "TRUST_RAMP" in stages
                and stages[-1] == "NONE"
                and len(recal_events) >= 3
            )
            checks.append(
                (
                    "Live Recalibration Recovery Gate",
                    f"stages={'->'.join(stages)}, events={len(recal_events)}",
                    recal_ok,
                )
            )

            # 5. Oracle Peek Strict Isolation Gate
            await client.post("/api/stream/control", json={"action": "set_oracle_peek", "oracle_peek": True})
            peek_on_ok = False
            for _ in range(10):
                raw = await asyncio.wait_for(ws.recv(), timeout=3.0)
                pkt = StreamPacket.model_validate_json(raw)
                if pkt.inference.oracle_clean_features is not None:
                    peek_on_ok = set(pkt.inference.oracle_clean_features.keys()) == set(MODALITIES)
                    break
            checks.append(
                (
                    "Oracle Peek Strict Isolation Gate",
                    f"off_hidden={peek_off_ok}, on_exposed={peek_on_ok}",
                    peek_off_ok and peek_on_ok,
                )
            )

        # 6. Live Edge Webcam/Mic Adapter Gate
        await client.post("/api/stream/control", json={"action": "pause"})
        await client.post("/api/live/reset-calibration")
        cal_ok = False
        for _ in range(15):
            r = await client.post(
                "/api/live/ingest",
                json={
                    "vision": [1.5, 0.14, 122.0, 0.22, 0.05, 4.1],
                    "audio": [52.0, 0.30, 0.35, 0.10, 950.0, 0.12],
                },
            )
            pkt = StreamPacket.model_validate(r.json())
            cal_ok = pkt.stream_state.live_calibrated and pkt.inference.sensor_statuses["vision"].value == "OBSERVED"

        occ_lat = None
        peers_ok = True
        for idx in range(6):
            r = await client.post(
                "/api/live/ingest",
                json={
                    "vision": [0.05, 0.01, 2.0, 0.02, 0.0, 0.4],
                    "audio": [52.0, 0.30, 0.35, 0.10, 950.0, 0.12],
                },
            )
            pkt = StreamPacket.model_validate(r.json())
            if occ_lat is None and pkt.inference.reconstructions["vision"].origin.value == "AI_INFERRED":
                occ_lat = idx
            if idx >= 2:
                for surv in ("audio", "vibration_imu", "proximity_env"):
                    if pkt.inference.sensor_statuses[surv].value != "OBSERVED":
                        peers_ok = False
        checks.append(
            (
                "Live Edge Webcam/Mic Adapter Gate",
                f"cal_ok={cal_ok}, occ_flip_frame={occ_lat} (<=3), peers_ok={peers_ok}",
                cal_ok and occ_lat is not None and occ_lat <= 3 and peers_ok,
            )
        )

        # 7. Narrator endpoint check
        narr_resp = await client.post("/api/narrator/brief", json={"scenario": "gate3_live_check"})
        narr_ok = False
        if narr_resp.status_code == 200:
            brief = IncidentBrief.model_validate(narr_resp.json())
            narr_ok = bool(brief.headline and brief.epistemic_summary and brief.telemetry.total_tokens > 0)
        checks.append(
            (
                "POST /api/narrator/brief Live Check",
                f"HTTP {narr_resp.status_code}, valid_brief={narr_ok}",
                narr_ok,
            )
        )

    return checks


def main() -> int:
    # Run 3-scenario narrator telemetry generator cleanly
    telem_payload = run_narrator_scenarios(ARTIFACTS_DIR, allow_live=True)
    telem_path = ARTIFACTS_DIR / "llm_token_telemetry.json"
    telem_ok = (
        telem_path.exists()
        and len(telem_payload["scenarios"]) == 3
        and telem_payload["aggregate_telemetry"]["realtime_perception_tokens_per_frame"] == 0
        and all(s["telemetry"]["total_tokens"] > 0 for s in telem_payload["scenarios"])
    )

    # Boot live uvicorn subprocess on port 8011 and verify end-to-end
    port = 8011
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )

    checks: list[tuple[str, str, bool]] = []
    server_ready = False
    try:
        base_http = f"http://127.0.0.1:{port}"
        base_ws = f"ws://127.0.0.1:{port}"
        for _ in range(40):
            try:
                resp = httpx.get(f"{base_http}/api/health", timeout=1.0)
                if resp.status_code == 200:
                    server_ready = True
                    break
            except Exception:
                time.sleep(0.25)

        if not server_ready:
            checks.append(("Live Uvicorn Subprocess Smoke Gate", "Server failed to become healthy", False))
        else:
            checks = asyncio.run(_run_live_server_checks(base_http, base_ws))
            checks.append(
                (
                    "LLM 3-Scenario Telemetry Artifact Gate",
                    f"mode={telem_payload['execution_mode']}, mean_tokens={telem_payload['aggregate_telemetry']['mean_total_tokens']}",
                    telem_ok,
                )
            )
            checks.append(
                (
                    "Live Uvicorn Subprocess Smoke Gate",
                    f"Port {port} booted and responded HTTP 200",
                    True,
                )
            )
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5)

    clean_exit = proc.returncode is not None
    if not clean_exit:
        checks.append(("Uvicorn Clean Shutdown", "Process did not exit", False))

    print("\n" + "=" * 108)
    print(f"{'Gate 3 Check':<42} | {'Measured Result':<54} | {'Status'}")
    print("-" * 108)
    all_ok = True
    for name, detail, ok in checks:
        all_ok = all_ok and ok
        print(f"{name:<42} | {detail:<54} | {'PASS' if ok else 'FAIL'}")
    print("=" * 108)
    print(f"Batch 3 Gate Overall: {'ALL PASSED' if all_ok else 'FAILED'}\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
