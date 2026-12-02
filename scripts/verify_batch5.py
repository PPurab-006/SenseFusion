"""End-to-end Batch 5 Gate 5 verification (FastAPI + Next.js + Chaos + LIVE_EDGE WS)."""

from __future__ import annotations

import asyncio
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx
import websockets

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.api.schemas import IncidentBrief, StreamPacket  # noqa: E402


def _kill_proc_group(proc: subprocess.Popen[bytes]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            proc.wait(timeout=5)
        except Exception:
            pass


async def _run_api_and_ws_checks(backend_url: str, ws_url: str) -> list[tuple[str, str, bool]]:
    checks: list[tuple[str, str, bool]] = []

    async with httpx.AsyncClient(base_url=backend_url, timeout=10.0) as client:
        # 1. Chaos API cycle
        r_sc = await client.post(
            "/api/stream/control",
            json={"action": "set_scenario", "scenario": "free_sandbox"},
        )
        r_inj = await client.post(
            "/api/faults/inject",
            json={"modality": "audio", "fault_type": "SNR_DEGRADED", "severity": 0.85},
        )
        await asyncio.sleep(0.35)
        r_rec = await client.post(
            "/api/faults/recover",
            json={"modality": "audio", "post_recovery_bias": 1.5},
        )
        await asyncio.sleep(0.25)
        r_clr = await client.post("/api/faults/clear-all")
        chaos_ok = all(
            r.status_code == 200 for r in (r_sc, r_inj, r_rec, r_clr)
        )
        checks.append(
            (
                "Chaos API Cycle (inject/recover/clear)",
                f"statuses={[r.status_code for r in (r_sc, r_inj, r_rec, r_clr)]}",
                chaos_ok,
            )
        )

        # 2. Benchmarks (15 subsets) + LLM Telemetry (3 scenarios) + Operator Brief
        r_b = await client.get("/api/benchmarks")
        r_t = await client.get("/api/telemetry/llm")
        r_n = await client.post("/api/narrator/brief", json={"scenario": "gate5_check"})

        b_ok = r_b.status_code == 200 and len(r_b.json()["ablation"]["per_subset"]) == 15
        t_ok = r_t.status_code == 200 and len(r_t.json()["scenarios"]) == 3
        n_ok = False
        if r_n.status_code == 200:
            br = IncidentBrief.model_validate(r_n.json())
            n_ok = bool(br.headline and br.observed_facts and br.inferred_estimates)
        checks.append(
            (
                "Benchmarks (15), LLM Telemetry (3), Brief",
                f"bench15={b_ok}, llm3={t_ok}, brief={n_ok}",
                b_ok and t_ok and n_ok,
            )
        )

        # 3. WebSocket LIVE_EDGE room calibration + occlusion flow
        await client.post(
            "/api/stream/control",
            json={"action": "set_mode", "mode": "LIVE_EDGE"},
        )
        await client.post("/api/live/reset-calibration")

        cal_done = False
        occ_flip_idx: int | None = None
        async with websockets.connect(f"{ws_url}/ws/stream") as ws:
            # Send 15 nominal room-scale frames matching useLiveEdgeCapture.ts
            for i in range(15):
                payload = {
                    "vision": [1.45 + 0.05 * (i % 3), 0.14, 122.0, 0.22, 0.05, 4.05],
                    "audio": [52.0, 0.30, 0.35, 0.10, 950.0, 0.12],
                    "camera_occluded_hint": False,
                    "timestamp_ms": int(time.time() * 1000),
                }
                await ws.send(json.dumps({"type": "live_input", "payload": payload}))
                pkt = StreamPacket.model_validate_json(
                    await asyncio.wait_for(ws.recv(), timeout=3.0)
                )
                cal_done = pkt.stream_state.live_calibrated

            # Send 5 simulated occluded dark-camera frames
            for j in range(5):
                payload = {
                    "vision": [0.04, 0.008, 2.0, 0.015, 0.0, 0.35],
                    "audio": [52.0, 0.30, 0.35, 0.10, 950.0, 0.12],
                    "camera_occluded_hint": True,
                    "timestamp_ms": int(time.time() * 1000),
                }
                await ws.send(json.dumps({"type": "live_input", "payload": payload}))
                pkt = StreamPacket.model_validate_json(
                    await asyncio.wait_for(ws.recv(), timeout=3.0)
                )
                if (
                    occ_flip_idx is None
                    and pkt.inference.reconstructions["vision"].origin.value == "AI_INFERRED"
                ):
                    occ_flip_idx = j

        checks.append(
            (
                "WS LIVE_EDGE Calibration & Occlusion",
                f"calibrated={cal_done}, occ_flip_frame={occ_flip_idx} (<=3)",
                cal_done and occ_flip_idx is not None and occ_flip_idx <= 3,
            )
        )

    return checks


def main() -> int:
    backend_port = 8013
    frontend_port = 3013
    backend_url = f"http://127.0.0.1:{backend_port}"
    ws_url = f"ws://127.0.0.1:{backend_port}"
    frontend_url = f"http://127.0.0.1:{frontend_port}"

    backend_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "uvicorn",
            "backend.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(backend_port),
            "--log-level",
            "warning",
        ],
        cwd=str(PROJECT_ROOT),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    env_fe = os.environ.copy()
    env_fe["NEXT_PUBLIC_API_URL"] = backend_url
    env_fe["NEXT_PUBLIC_WS_URL"] = f"{ws_url}/ws/stream"

    frontend_proc = subprocess.Popen(
        ["npm", "run", "start", "--", "-p", str(frontend_port), "-H", "127.0.0.1"],
        cwd=str(FRONTEND_DIR),
        env=env_fe,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    checks: list[tuple[str, str, bool]] = []
    try:
        be_ok = False
        for _ in range(40):
            try:
                if httpx.get(f"{backend_url}/api/health", timeout=1.0).status_code == 200:
                    be_ok = True
                    break
            except Exception:
                time.sleep(0.25)

        fe_ok = False
        fe_html = ""
        for _ in range(40):
            try:
                r = httpx.get(f"{frontend_url}/", timeout=2.0)
                if r.status_code == 200:
                    fe_html = r.text
                    fe_ok = "SENSEFUSION" in fe_html and "Application error" not in fe_html
                    break
            except Exception:
                time.sleep(0.25)

        checks.append(
            (
                "Next.js Production SSR (port 3013)",
                f"backend={be_ok}, frontend_ssr={fe_ok}",
                be_ok and fe_ok,
            )
        )

        if be_ok:
            checks.extend(asyncio.run(_run_api_and_ws_checks(backend_url, ws_url)))
    finally:
        _kill_proc_group(frontend_proc)
        _kill_proc_group(backend_proc)

    clean_exit = frontend_proc.poll() is not None and backend_proc.poll() is not None
    checks.append(
        (
            "Subprocess Clean Shutdown",
            f"backend_rc={backend_proc.returncode}, frontend_rc={frontend_proc.returncode}",
            clean_exit,
        )
    )

    print("\n" + "=" * 104)
    print(f"{'Gate 5 Check':<42} | {'Measured Result':<48} | {'Status'}")
    print("-" * 104)
    all_ok = True
    for name, detail, ok in checks:
        all_ok = all_ok and ok
        print(f"{name:<42} | {detail:<48} | {'PASS' if ok else 'FAIL'}")
    print("=" * 104)
    print(f"Batch 5 Gate Overall: {'ALL PASSED' if all_ok else 'FAILED'}\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
