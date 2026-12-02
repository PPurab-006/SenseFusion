"""End-to-end Batch 4 Gate 4 verification (live FastAPI + Next.js production server)."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FRONTEND_DIR = PROJECT_ROOT / "frontend"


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


def main() -> int:
    backend_port = 8012
    frontend_port = 3012
    backend_url = f"http://127.0.0.1:{backend_port}"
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
    env_fe["NEXT_PUBLIC_WS_URL"] = f"ws://127.0.0.1:{backend_port}/ws/stream"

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
        # 1. Wait for FastAPI backend
        backend_ready = False
        health_json = {}
        for _ in range(40):
            try:
                r = httpx.get(f"{backend_url}/api/health", timeout=1.0)
                if r.status_code == 200:
                    health_json = r.json()
                    backend_ready = health_json.get("status") == "ok"
                    break
            except Exception:
                time.sleep(0.25)

        checks.append(
            (
                "Backend /api/health (port 8012)",
                f"ready={backend_ready}, device={health_json.get('device')}",
                backend_ready,
            )
        )

        # 2. Verify /api/stream/history
        hist_ok = False
        hist_frames = 0
        if backend_ready:
            time.sleep(0.4)
            rh = httpx.get(f"{backend_url}/api/stream/history?limit=10", timeout=3.0)
            if rh.status_code == 200:
                hj = rh.json()
                hist_frames = len(hj.get("frames", []))
                hist_ok = "stream_state" in hj and hist_frames >= 1
        checks.append(
            (
                "Backend /api/stream/history",
                f"valid={hist_ok}, hydrated_frames={hist_frames}",
                hist_ok,
            )
        )

        # 3. Wait for Next.js production server
        fe_ready = False
        fe_html = ""
        fe_status = 0
        for _ in range(40):
            try:
                rf = httpx.get(f"{frontend_url}/", timeout=2.0)
                fe_status = rf.status_code
                if rf.status_code == 200:
                    fe_html = rf.text
                    fe_ready = True
                    break
            except Exception:
                time.sleep(0.25)

        has_brand = "SENSEFUSION" in fe_html and "EPISTEMIC" in fe_html
        no_error_overlay = (
            "Application error" not in fe_html
            and "NEXT_NOT_FOUND" not in fe_html
            and "__next_error__" not in fe_html
        )
        checks.append(
            (
                "Next.js Production SSR (port 3012)",
                f"HTTP {fe_status}, brand={has_brand}, clean_html={no_error_overlay}",
                fe_ready and has_brand and no_error_overlay,
            )
        )
    finally:
        _kill_proc_group(frontend_proc)
        _kill_proc_group(backend_proc)

    clean_shutdown = (
        frontend_proc.poll() is not None and backend_proc.poll() is not None
    )
    checks.append(
        (
            "Subprocess Clean Shutdown",
            f"backend_rc={backend_proc.returncode}, frontend_rc={frontend_proc.returncode}",
            clean_shutdown,
        )
    )

    print("\n" + "=" * 100)
    print(f"{'Gate 4 Check':<40} | {'Measured Result':<46} | {'Status'}")
    print("-" * 100)
    all_ok = True
    for name, detail, ok in checks:
        all_ok = all_ok and ok
        print(f"{name:<40} | {detail:<46} | {'PASS' if ok else 'FAIL'}")
    print("=" * 100)
    print(f"Batch 4 Gate Overall: {'ALL PASSED' if all_ok else 'FAILED'}\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
