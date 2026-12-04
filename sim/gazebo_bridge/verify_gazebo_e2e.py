"""Full zero-mock live Gazebo + ROS 2 + FastAPI + Next.js + Playwright E2E test.

Starts:
  1. Headless Gazebo Jetty 10.5.0 with EGL rendering (`gz sim -r -s --headless-rendering`)
  2. `ros_gz_bridge parameter_bridge` (`/drone/camera`, `/drone/imu`, `/drone/scan`, `/drone/odom`, `/drone/cmd_vel`)
  3. Real FastAPI backend (`SENSEFUSION_ARTIFACTS_DIR=sim/gazebo_bridge/artifacts_drone`)
  4. Real Next.js frontend (`npm run start`)
  5. Foreground `sim/gazebo_bridge/bridge_node.py` with stdin pipe for key injection
  6. Playwright Chromium (`1920x1080`) verifying live DOM badges, dynamic coverage floor,
     all Chaos Deck button transitions (`Kill`, `Freeze`, `Recover +1.5σ`, `Clear`), and
     interactive `bridge_node.py` fault keys `1` & `0`, saving screenshots to `/tmp/gazebo_e2e_verify/`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DRONE_ART_DIR = PROJECT_ROOT / "sim" / "gazebo_bridge" / "artifacts_drone"
DRONE_DATA_PATH = PROJECT_ROOT / "sim" / "gazebo_bridge" / "data" / "gazebo_episodes.npz"
WORLD_PATH = PROJECT_ROOT / "sim" / "gazebo_bridge" / "worlds" / "drone_arena.sdf"
TOPICS_SNAPSHOT_PATH = PROJECT_ROOT / "sim" / "gazebo_bridge" / "gz_topics_snapshot.txt"
PX4_MODELS_DIR = Path(
    os.environ.get(
        "PX4_MODELS_DIR",
        str(Path.home() / "PX4-Autopilot" / "Tools" / "simulation" / "gz" / "models"),
    )
)
SCREENSHOT_DIR = Path("/tmp/gazebo_e2e_verify")

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http_get_json(url: str, timeout: float = 2.0) -> Optional[dict[str, Any]]:
    try:
        with _NO_PROXY_OPENER.open(url, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            return json.loads(resp.read().decode("utf-8"))
    except Exception:
        return None


def audit_dataset_and_report() -> dict[str, Any]:
    """Verify strict episode-level zero leakage and report <-> JSON consistency."""
    npz = np.load(DRONE_DATA_PATH, allow_pickle=False)
    ep_ids = np.asarray(npz["episode_id"], dtype=np.int64)
    splits = np.asarray(npz["split"])
    y = np.asarray(npz["y"], dtype=np.int64)

    train_eps = set(int(e) for e in ep_ids[splits == "train"])
    cal_eps = set(int(e) for e in ep_ids[splits == "cal"])
    test_eps = set(int(e) for e in ep_ids[splits == "test"])

    assert train_eps.isdisjoint(cal_eps), "Leakage: train vs cal"
    assert train_eps.isdisjoint(test_eps), "Leakage: train vs test"
    assert cal_eps.isdisjoint(test_eps), "Leakage: cal vs test"

    stats = json.loads((DRONE_ART_DIR / "dataset_stats.json").read_text(encoding="utf-8"))
    train_idx = np.where(splits == "train")[0]
    for m in ("vision", "audio", "vibration_imu", "proximity_env"):
        arr = np.asarray(npz[m], dtype=np.float64)[train_idx]
        max_mean_diff = float(np.max(np.abs(arr.mean(axis=0) - np.asarray(stats["mean"][m]))))
        assert max_mean_diff < 1e-4, f"dataset_stats mean mismatch on {m}: {max_mean_diff}"

    bench = json.loads((DRONE_ART_DIR / "benchmark_results.json").read_text(encoding="utf-8"))
    report_txt = (DRONE_ART_DIR / "drone_eval_report.md").read_text(encoding="utf-8")
    summary = bench["ablation"]["summary"]
    recon = bench["ablation"]["reconstruction"]

    expected_floor = f"{summary['min_subset_coverage'] * 100:.2f}%"
    expected_acc = f"{summary['decf_full_accuracy'] * 100:.2f}%"
    expected_rmse_cut = f"{recon['overall_rmse_reduction_pct']:.2f}%"
    assert expected_floor in report_txt, f"Missing floor {expected_floor} in drone_eval_report.md"
    assert expected_acc in report_txt, f"Missing acc {expected_acc} in drone_eval_report.md"
    assert expected_rmse_cut in report_txt, f"Missing RMSE cut {expected_rmse_cut} in drone_eval_report.md"

    for c in range(5):
        for sp in ("train", "cal", "test"):
            assert int(np.sum(y[splits == sp] == c)) > 0, f"Missing class {c} in {sp}"

    return {
        "train_episodes": sorted(train_eps),
        "cal_episodes": sorted(cal_eps),
        "test_episodes": sorted(test_eps),
        "expected_floor_pct": round(summary["min_subset_coverage"] * 100.0, 1),
    }


def _kill_pg(proc: Optional[subprocess.Popen[Any]]) -> None:
    if proc is None:
        return
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
        proc.wait(timeout=5)
    except Exception:
        try:
            proc.kill()
        except Exception:
            pass


def _pick_free_port(preferred: int) -> int:
    """Return `preferred` if un-bound on both 127.0.0.1 and 0.0.0.0, else pick an ephemeral port."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                # Also verify loopback doesn't already answer a connection on 0.0.0.0
                chosen = int(s.getsockname()[1])
                if port != 0:
                    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as chk:
                        if chk.connect_ex(("127.0.0.1", chosen)) == 0:
                            continue
                return chosen
            except OSError:
                continue
    raise RuntimeError(f"Could not find free port near {preferred}")


def _wait_for_http(url: str, timeout_s: float = 30.0) -> None:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        try:
            with _NO_PROXY_OPENER.open(url, timeout=1.5) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.4)
    raise RuntimeError(f"Timed out waiting for {url}")


def _wait_condition(fn, timeout_s: float = 15.0, poll_s: float = 0.25, desc: str = "condition") -> Any:
    t0 = time.monotonic()
    last_val = None
    while time.monotonic() - t0 < timeout_s:
        last_val = fn()
        if last_val:
            return last_val
        time.sleep(poll_s)
    raise AssertionError(f"Timed out waiting for {desc} (last={last_val})")


def main() -> int:
    parser = argparse.ArgumentParser(description="Live Gazebo + Backend + UI + Playwright E2E Verification")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--web-port", type=int, default=8008)
    args = parser.parse_args()

    SCREENSHOT_DIR.mkdir(parents=True, exist_ok=True)
    audit = audit_dataset_and_report()
    print(f"[Audit] Zero episode leakage verified. Expected drone coverage floor = {audit['expected_floor_pct']:.1f}%")

    base_env = os.environ.copy()
    base_env["NO_PROXY"] = f"{base_env.get('NO_PROXY', '')},127.0.0.1,localhost".strip(",")
    base_env["no_proxy"] = base_env["NO_PROXY"]
    base_env["SENSEFUSION_ARTIFACTS_DIR"] = str(DRONE_ART_DIR)
    if PX4_MODELS_DIR.exists():
        prev_res = base_env.get("GZ_SIM_RESOURCE_PATH", "")
        base_env["GZ_SIM_RESOURCE_PATH"] = f"{PX4_MODELS_DIR}:{prev_res}" if prev_res else str(PX4_MODELS_DIR)

    # Unique GZ partition / ROS domain so verification never collides with stale background sims
    base_env["GZ_PARTITION"] = "sf_e2e_verify"
    base_env["ROS_DOMAIN_ID"] = "77"

    api_port = _pick_free_port(args.api_port)
    web_port = _pick_free_port(args.web_port)
    if api_port != args.api_port or web_port != args.web_port:
        print(f"[Ports] Reassigned busy host ports ({args.api_port}/{args.web_port}) -> isolated ({api_port}/{web_port})")

    api_url = f"http://127.0.0.1:{api_port}"
    web_url = f"http://127.0.0.1:{web_port}"

    procs: list[Optional[subprocess.Popen[Any]]] = []
    try:
        # 1. Start FastAPI backend with DRONE_GAZEBO artifacts
        api_log = open(SCREENSHOT_DIR / "backend.log", "w", encoding="utf-8")
        p_api = subprocess.Popen(
            [
                str(PROJECT_ROOT / ".venv" / "bin" / "uvicorn"),
                "backend.api.main:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(api_port),
            ],
            cwd=str(PROJECT_ROOT),
            env=base_env,
            stdout=api_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs.append(p_api)
        _wait_for_http(f"{api_url}/api/health", timeout_s=30.0)
        assert p_api.poll() is None, f"Backend exited early (check {SCREENSHOT_DIR / 'backend.log'})!"
        print(f"[Stack] Backend ready at {api_url}")

        # 2. Start production Next.js frontend server
        web_log = open(SCREENSHOT_DIR / "frontend.log", "w", encoding="utf-8")
        web_env = base_env.copy()
        web_env["NEXT_PUBLIC_API_URL"] = api_url
        web_env["NEXT_PUBLIC_WS_URL"] = f"ws://127.0.0.1:{api_port}/ws/stream"
        p_web = subprocess.Popen(
            ["npx", "next", "start", "-H", "127.0.0.1", "-p", str(web_port)],
            cwd=str(PROJECT_ROOT / "frontend"),
            env=web_env,
            stdout=web_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs.append(p_web)
        _wait_for_http(web_url, timeout_s=30.0)
        assert p_web.poll() is None, f"Frontend exited early (check {SCREENSHOT_DIR / 'frontend.log'})!"
        print(f"[Stack] Frontend ready at {web_url}")

        # 3. Start headless Gazebo Jetty 10.5.0 with EGL headless rendering
        gz_log = open(SCREENSHOT_DIR / "gazebo.log", "w", encoding="utf-8")
        p_gz = subprocess.Popen(
            ["gz", "sim", "-s", "-r", "--headless-rendering", str(WORLD_PATH)],
            cwd=str(PROJECT_ROOT),
            env=base_env,
            stdout=gz_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs.append(p_gz)

        # Poll `gz topic -l` until Ogre2 EGL camera/lidar + IMU/odom topics all advertise
        req_topics = ("/drone/camera", "/drone/imu", "/drone/scan", "/drone/odom")
        tp_out = ""
        t_wait_tp = time.monotonic() + 18.0
        while time.monotonic() < t_wait_tp:
            tp_res = subprocess.run(
                ["gz", "topic", "-l"],
                env=base_env,
                capture_output=True,
                text=True,
                timeout=5,
                check=False,
            )
            tp_out = tp_res.stdout
            if all(t in tp_out for t in req_topics):
                break
            time.sleep(0.5)

        TOPICS_SNAPSHOT_PATH.write_text(tp_out, encoding="utf-8")
        for tname in req_topics:
            assert tname in tp_out, f"Missing Gazebo topic {tname} in gz_topics_snapshot.txt"

        odom_t1 = subprocess.run(
            ["gz", "topic", "-e", "-t", "/drone/odom", "-n", "1"],
            env=base_env,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
        time.sleep(1.5)
        odom_t2 = subprocess.run(
            ["gz", "topic", "-e", "-t", "/drone/odom", "-n", "1"],
            env=base_env,
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        ).stdout
        m_z = re.search(r"position\s*\{[^}]*z:\s*([0-9.\-eE]+)", odom_t2)
        assert m_z is not None, f"Could not parse z from /drone/odom:\n{odom_t2}"
        z_val = float(m_z.group(1))
        assert 1.4 <= z_val <= 2.0, f"Drone z={z_val} outside upright [1.4, 2.0]!"
        assert odom_t1 != odom_t2, "Drone pose did not advance between odom samples!"
        print(f"[Gazebo] Verified 4 topics live in {TOPICS_SNAPSHOT_PATH.name}; z={z_val:.3f} m advancing cleanly.")

        # 4. Start ros_gz_bridge + foreground bridge_node.py (system python with ROS 2 Humble/Lyrical)
        ros_log = open(SCREENSHOT_DIR / "ros_bridge.log", "w", encoding="utf-8")
        p_ros = subprocess.Popen(
            [
                "ros2",
                "run",
                "ros_gz_bridge",
                "parameter_bridge",
                "/drone/camera@sensor_msgs/msg/Image[gz.msgs.Image",
                "/drone/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
                "/drone/scan@sensor_msgs/msg/LaserScan[gz.msgs.LaserScan",
                "/drone/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry",
                "/drone/cmd_vel@geometry_msgs/msg/Twist]gz.msgs.Twist",
            ],
            cwd=str(PROJECT_ROOT),
            env=base_env,
            stdout=ros_log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        procs.append(p_ros)
        time.sleep(1.8)

        bridge_log = open(SCREENSHOT_DIR / "bridge_node.log", "w", encoding="utf-8")
        p_bridge = subprocess.Popen(
            ["python3", str(PROJECT_ROOT / "sim" / "gazebo_bridge" / "bridge_node.py"), "--backend-url", api_url],
            cwd=str(PROJECT_ROOT),
            env=base_env,
            stdin=subprocess.PIPE,
            stdout=bridge_log,
            stderr=subprocess.STDOUT,
            text=True,
            start_new_session=True,
        )
        procs.append(p_bridge)

        # Wait until Gazebo packets are live on backend
        _wait_condition(
            lambda: (_http_get_json(f"{api_url}/api/stream/state") or {}).get("stream_state", {}).get("active_source")
            == "gazebo_x500",
            timeout_s=15.0,
            desc="gazebo_x500 active source",
        )
        print("[Bridge] Gazebo telemetry streaming into SenseFusion backend.")

        # 5. Launch Playwright Chromium (1920x1080) & execute Checks A-E
        from playwright.sync_api import sync_playwright

        console_errors: list[str] = []
        with sync_playwright() as pw:
            browser = pw.chromium.launch(headless=True)
            context = browser.new_context(viewport={"width": 1920, "height": 1080})
            page = context.new_page()
            page.on("console", lambda msg: console_errors.append(msg.text) if msg.type == "error" else None)
            page.on("pageerror", lambda err: console_errors.append(str(err)))

            page.goto(f"{web_url}/?api={api_url}", wait_until="networkidle")
            page.get_by_test_id("badge-active-source").wait_for(state="visible", timeout=10000)

            # Check A: Healthy Baseline (8s sampling via API + UI DOM checks)
            t_end = time.monotonic() + 8.0
            fps_samples: list[float] = []
            seen_classes: set[str] = set()
            healthy_count = 0
            total_samples = 0
            while time.monotonic() < t_end:
                hist = _http_get_json(f"{api_url}/api/stream/history?limit=15")
                if hist and hist.get("frames"):
                    latest = hist["frames"][-1]
                    st = hist["stream_state"]
                    if st["fps_actual"] > 0:
                        fps_samples.append(float(st["fps_actual"]))
                    seen_classes.add(latest["predicted_label"])
                    total_samples += 1
                    if (
                        abs(float(latest["epistemic_integrity"]) - 100.0) < 1e-3
                        and all(v == "OBSERVED" for v in latest["sensor_statuses"].values())
                        and latest["operational_gate"] == "AUTONOMOUS"
                    ):
                        healthy_count += 1
                time.sleep(0.25)

            page_text = page.locator("body").inner_text()
            assert "GAZEBO X500" in page_text, "UI missing GAZEBO X500 badge"
            assert "MODEL: DRONE_GAZEBO" in page_text, "UI missing MODEL: DRONE_GAZEBO badge"
            floor_text = page.get_by_test_id("coverage-floor-pill").inner_text()
            assert f"{audit['expected_floor_pct']:.1f}% FLOOR" in floor_text, (
                f"Expected dynamic coverage floor {audit['expected_floor_pct']:.1f}% in pill, got {floor_text!r}"
            )
            for mod_lbl in ("GAZEBO CAMERA", "GAZEBO IMU", "GAZEBO LIDAR", "SYNTHETIC ROTOR PROXY"):
                assert mod_lbl in page_text, f"Missing modality origin label {mod_lbl} in UI"

            mean_fps = sum(fps_samples) / max(1, len(fps_samples))
            healthy_pct = 100.0 * healthy_count / max(1, total_samples)
            assert 8.0 <= mean_fps <= 12.5, f"Rate out of [8.0, 12.5] Hz bounds: {mean_fps:.2f}"
            assert healthy_pct >= 90.0, f"Healthy frames {healthy_pct:.1f}% < 90%"
            assert len(seen_classes) >= 2, f"Expected >=2 distinct classes seen live, got {seen_classes}"

            page.screenshot(path=str(SCREENSHOT_DIR / "01_healthy_drone.png"), full_page=False)
            print(
                f"[Check A PASSED] rate={mean_fps:.2f} Hz | healthy={healthy_pct:.1f}% | "
                f"floor={floor_text} | classes={sorted(seen_classes)}"
            )

            # Check B: Click UI Chaos Deck: Kill Vision (`chaos-vision-kill`)
            page.get_by_test_id("chaos-vision-kill").click()
            pkt_b = _wait_condition(
                lambda: (
                    (h := _http_get_json(f"{api_url}/api/stream/history?limit=3"))
                    and h["frames"]
                    and h["frames"][-1]["reconstructions"]["vision"]["origin"] == "AI_INFERRED"
                    and h["frames"][-1]
                ),
                timeout_s=8.0,
                desc="UI Kill Vision -> AI_INFERRED",
            )
            assert pkt_b["per_modality_vacuity"]["vision"] >= 0.99
            assert abs(float(pkt_b["epistemic_integrity"]) - 75.0) < 1e-3
            assert all(pkt_b["sensor_statuses"][m] == "OBSERVED" for m in ("audio", "vibration_imu", "proximity_env"))
            page.screenshot(path=str(SCREENSHOT_DIR / "02_vision_killed.png"), full_page=False)
            print(
                f"[Check B PASSED] Vision Kill -> AI_INFERRED u={pkt_b['per_modality_vacuity']['vision']:.3f} | "
                f"integrity={pkt_b['epistemic_integrity']:.1f}% | gate={pkt_b['operational_gate']}"
            )

            # Check C: Click UI Chaos Deck: Freeze IMU (`chaos-imu-freeze`) + Kill Proximity (`chaos-proximity-kill`)
            page.get_by_test_id("chaos-imu-freeze").click()
            page.get_by_test_id("chaos-proximity-kill").click()
            pkt_c = _wait_condition(
                lambda: (
                    (h := _http_get_json(f"{api_url}/api/stream/history?limit=3"))
                    and h["frames"]
                    and h["frames"][-1]["operational_gate"] == "SAFE_DEFER"
                    and h["frames"][-1]["sensor_statuses"]["vibration_imu"] == "MISSING"
                    and h["frames"][-1]["sensor_statuses"]["proximity_env"] == "MISSING"
                    and h["frames"][-1]
                ),
                timeout_s=10.0,
                desc="Multi-fault SAFE_DEFER",
            )
            assert pkt_c["conformal_set_size"] > 1 or pkt_c["combined_vacuity"] >= 0.65
            page.screenshot(path=str(SCREENSHOT_DIR / "03_multi_fault_defer.png"), full_page=False)
            print(
                f"[Check C PASSED] Multi-fault -> gate={pkt_c['operational_gate']} | "
                f"|C|={pkt_c['conformal_set_size']} | vac={pkt_c['combined_vacuity']:.3f}"
            )

            # Check D: Recover IMU & Prox clean, then Vision Recover +1.5σ (`chaos-vision-recover-bias`)
            page.get_by_test_id("chaos-imu-recover-clean").click()
            page.get_by_test_id("chaos-proximity-recover-clean").click()
            time.sleep(0.3)
            page.get_by_test_id("chaos-vision-recover-bias").click()

            recal_stages_seen: list[str] = []
            t_rec = time.monotonic() + 12.0
            vision_done = False
            saved_recal_shot = False
            while time.monotonic() < t_rec:
                h = _http_get_json(f"{api_url}/api/stream/history?limit=15")
                if h and h["frames"]:
                    for fr in h["frames"]:
                        st_v = fr["reconstructions"]["vision"]["recalibration_stage"]
                        if st_v != "NONE" and (not recal_stages_seen or recal_stages_seen[-1] != st_v):
                            recal_stages_seen.append(st_v)
                    latest = h["frames"][-1]
                    if not saved_recal_shot and latest["sensor_statuses"]["vision"] == "RECALIBRATING":
                        page.screenshot(path=str(SCREENSHOT_DIR / "04_vision_recalibrating.png"), full_page=False)
                        saved_recal_shot = True
                    if (
                        len(recal_stages_seen) >= 2
                        and latest["sensor_statuses"]["vision"] == "OBSERVED"
                        and abs(float(latest["epistemic_integrity"]) - 100.0) < 1e-3
                    ):
                        vision_done = True
                        break
                time.sleep(0.15)
            assert vision_done, f"Vision recalibration did not complete back to OBSERVED (stages={recal_stages_seen})"
            assert "QUARANTINE" in recal_stages_seen or "BIAS_AUDIT" in recal_stages_seen or "TRUST_RAMP" in recal_stages_seen
            print(f"[Check D PASSED] Vision Recover +1.5σ -> stages={recal_stages_seen} -> OBSERVED (100% Integrity)")

            # Check E: Interactive bridge_node.py Fault Keys (`1` = Blackout, `0` = Clear) via stdin
            assert p_bridge.stdin is not None
            p_bridge.stdin.write("1\n")
            p_bridge.stdin.flush()
            pkt_e1 = _wait_condition(
                lambda: (
                    (h := _http_get_json(f"{api_url}/api/stream/history?limit=3"))
                    and h["frames"]
                    and h["frames"][-1]["reconstructions"]["vision"]["origin"] == "AI_INFERRED"
                    and h["frames"][-1]["sensor_statuses"]["vision"] == "MISSING"
                    and h["frames"][-1]
                ),
                timeout_s=8.0,
                desc="Bridge Key 1 -> Vision Blackout",
            )
            p_bridge.stdin.write("0\n")
            p_bridge.stdin.flush()
            pkt_e0 = _wait_condition(
                lambda: (
                    (h := _http_get_json(f"{api_url}/api/stream/history?limit=3"))
                    and h["frames"]
                    and h["frames"][-1]["sensor_statuses"]["vision"] == "OBSERVED"
                    and abs(float(h["frames"][-1]["epistemic_integrity"]) - 100.0) < 1e-3
                    and h["frames"][-1]
                ),
                timeout_s=10.0,
                desc="Bridge Key 0 -> All Clean OBSERVED",
            )
            print(
                f"[Check E PASSED] Bridge Key 1 -> Vision {pkt_e1['sensor_statuses']['vision']} (75%), "
                f"Key 0 -> {pkt_e0['sensor_statuses']['vision']} ({pkt_e0['epistemic_integrity']:.0f}%)"
            )

            assert not console_errors, f"Browser console errors detected: {console_errors}"
            print("[Console] ZERO browser console / page errors confirmed.")
            browser.close()

    finally:
        for pr in reversed(procs):
            _kill_pg(pr)

    print("\nALL LIVE GAZEBO + BACKEND + PLAYWRIGHT E2E CHECKS PASSED!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
