"""ROS 2 Lyrical + Mock Gazebo Bridge streaming 10 Hz sensor vectors to SenseFusion."""

from __future__ import annotations

import argparse
import json
import math
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sim.gazebo_bridge.fault_injector import BridgeFaultInjector  # noqa: E402
from sim.gazebo_bridge.features import (  # noqa: E402
    GazeboFeatureExtractor,
    HoverAnchorCalibrator,
    SYNTHETIC_AUDIO_TAG,
)
from sim.gazebo_bridge.pilot import KinematicSlalomPilot  # noqa: E402

DRONE_ARTIFACTS_DIR = Path(__file__).resolve().parent / "artifacts_drone"
DRONE_STATS_PATH = DRONE_ARTIFACTS_DIR / "dataset_stats.json"
DEFAULT_MODALITY_ORIGINS: dict[str, str] = {
    "vision": "GAZEBO CAMERA",
    "audio": "SYNTHETIC ROTOR PROXY",
    "imu": "GAZEBO IMU",
    "proximity": "GAZEBO LIDAR",
}


class MockGazeboWorldGenerator:
    """Pure-Python Gazebo-style Image/Imu/LaserScan/Odometry stream for tests & offline demos."""

    def __init__(self, width: int = 160, height: int = 120, seed: int = 2026) -> None:
        self.width = width
        self.height = height
        self._rng = np.random.default_rng(seed)
        self._step = 0
        self._yy, self._xx = np.mgrid[0:height, 0:width]

    def next_messages(self, dt: float = 0.1) -> dict[str, Any]:
        t = self._step * dt
        self._step += 1

        # Figure-8 patrol kinematics
        x = 5.0 * math.sin(0.28 * t)
        y = 2.0 * math.sin(0.56 * t)
        vx = 5.0 * 0.28 * math.cos(0.28 * t)
        vy = 2.0 * 0.56 * math.cos(0.56 * t)
        ax = -5.0 * (0.28 ** 2) * math.sin(0.28 * t)
        ay = -2.0 * (0.56 ** 2) * math.sin(0.56 * t)

        # Rich moving checkerboard/pillar synthetic RGB image (R8G8B8)
        shift_x = int(round(t * 14.0))
        shift_y = int(round(math.sin(0.6 * t) * 8.0))
        pattern = (((self._xx + shift_x) // 16 + (self._yy + shift_y) // 16) % 2) * 120 + 65
        pillar_mask = (np.abs(self._xx - int(self.width * (0.5 + 0.28 * math.sin(0.45 * t)))) < 14)
        rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        rgb[:, :, 0] = np.clip(pattern + self._rng.integers(-6, 7, size=(self.height, self.width)), 10, 245)
        rgb[:, :, 1] = np.clip(pattern + 20 + pillar_mask * 45, 10, 250)
        rgb[:, :, 2] = np.clip(pattern + (1 - pillar_mask) * 15, 10, 240)

        image_msg = SimpleNamespace(
            width=self.width,
            height=self.height,
            encoding="rgb8",
            data=rgb.tobytes(),
        )

        imu_msg = SimpleNamespace(
            linear_acceleration=SimpleNamespace(
                x=float(ax + self._rng.normal(0.0, 0.12)),
                y=float(ay + self._rng.normal(0.0, 0.12)),
                z=float(0.05 * math.sin(1.2 * t) + self._rng.normal(0.0, 0.15)),
            ),
            angular_velocity=SimpleNamespace(
                x=float(0.04 * math.sin(0.8 * t) + self._rng.normal(0.0, 0.015)),
                y=float(0.04 * math.cos(0.8 * t) + self._rng.normal(0.0, 0.015)),
                z=float(0.25 * math.cos(0.35 * t) + self._rng.normal(0.0, 0.018)),
            ),
        )

        # 180-ray forward laser scan reacting cleanly to patrol phase + moving hazard
        angles = np.linspace(-math.pi / 2.0, math.pi / 2.0, 180)
        base_dist = 7.5 - 2.2 * math.cos(0.5 * t)
        pillar_bump = 2.8 * np.exp(-((angles - 0.35 * math.sin(0.4 * t)) / 0.18) ** 2)
        ranges = np.clip(
            base_dist - pillar_bump + self._rng.normal(0.0, 0.02, size=180),
            0.25,
            15.0,
        )
        scan_msg = SimpleNamespace(
            ranges=ranges.tolist(),
            range_min=0.20,
            range_max=15.0,
        )

        odom_msg = SimpleNamespace(
            pose=SimpleNamespace(pose=SimpleNamespace(position=SimpleNamespace(x=x, y=y, z=1.65))),
            twist=SimpleNamespace(
                twist=SimpleNamespace(
                    linear=SimpleNamespace(x=vx, y=vy, z=0.08 * math.cos(1.1 * t)),
                    angular=SimpleNamespace(x=0.0, y=0.0, z=0.25 * math.cos(0.35 * t)),
                )
            ),
        )

        return {
            "image": image_msg,
            "imu": imu_msg,
            "scan": scan_msg,
            "odom": odom_msg,
        }


class SenseFusionHttpPoster:
    """Proxy-safe urllib HTTP client posting 10 Hz LiveEdgeInput packets."""

    def __init__(self, backend_url: str, endpoint: str = "/api/live/ingest") -> None:
        self.backend_url = backend_url.rstrip("/")
        self.endpoint = endpoint if endpoint.startswith("/") else f"/{endpoint}"
        self._opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    def post_json(self, path: str, body: Optional[dict[str, Any]] = None, timeout: float = 2.0) -> tuple[int, dict[str, Any]]:
        data = json.dumps(body if body is not None else {}).encode("utf-8")
        req = urllib.request.Request(
            f"{self.backend_url}{path}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with self._opener.open(req, timeout=timeout) as resp:
                raw = resp.read().decode("utf-8", errors="replace")
                return int(resp.status), json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            return int(exc.code), {}
        except Exception:
            return 0, {}

    def switch_to_live_edge(self) -> bool:
        code, _ = self.post_json("/api/stream/control", {"action": "set_mode", "mode": "LIVE_EDGE"})
        if code == 200:
            self.post_json("/api/live/reset-calibration", {})
            return True
        return False

    def ingest(self, payload: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        code, data = self.post_json(self.endpoint, payload)
        # Fallback if caller explicitly passed /api/stream/live-input alias on unmodified backend
        if code == 404 and self.endpoint != "/api/live/ingest":
            self.endpoint = "/api/live/ingest"
            code, data = self.post_json(self.endpoint, payload)
        return code, data


class SenseFusionBridgeRunner:
    """Coordinates message buffering, 20-frame hover anchoring, fault injection, and 10 Hz posting."""

    def __init__(
        self,
        poster: SenseFusionHttpPoster,
        extractor: Optional[GazeboFeatureExtractor] = None,
        calibrator: Optional[HoverAnchorCalibrator] = None,
        injector: Optional[BridgeFaultInjector] = None,
        rate_hz: float = 10.0,
        scripted_demo: bool = False,
        on_packet_fn: Optional[Callable[[dict[str, Any], int, dict[str, Any]], None]] = None,
        passthrough_raw: Optional[bool] = None,
    ) -> None:
        self.poster = poster
        self.extractor = extractor or GazeboFeatureExtractor(
            nominal_dt=1.0 / max(1.0, rate_hz),
            ema_alpha=0.45,
        )
        # If trained drone artifacts exist and caller didn't supply a street calibrator, pass raw Gazebo physics directly
        if passthrough_raw is None:
            self.passthrough_raw = (calibrator is None) and DRONE_STATS_PATH.exists()
        else:
            self.passthrough_raw = bool(passthrough_raw)
        self.calibrator = calibrator or HoverAnchorCalibrator(anchor_frames=20)
        if injector is not None:
            self.injector = injector
        else:
            stats_p = DRONE_STATS_PATH if (self.passthrough_raw and DRONE_STATS_PATH.exists()) else None
            self.injector = BridgeFaultInjector(stats_path=stats_p)
        self.rate_hz = max(1.0, float(rate_hz))
        self.scripted_demo = scripted_demo
        self.on_packet_fn = on_packet_fn

        self._lock = threading.Lock()
        self._latest_image: Any = None
        self._latest_imu: Any = None
        self._latest_scan: Any = None
        self._latest_odom: Any = None
        self._step = 0
        self._start_t: Optional[float] = None
        self._last_tick_t: Optional[float] = None
        self._hz_ema = self.rate_hz
        self._conflict_streak = 0
        self._last_conflict_warn_step = -100
        self.rate_conflict_detected = False

    def update_image(self, msg: Any) -> None:
        with self._lock:
            self._latest_image = msg

    def update_imu(self, msg: Any) -> None:
        with self._lock:
            self._latest_imu = msg

    def update_scan(self, msg: Any) -> None:
        with self._lock:
            self._latest_scan = msg

    def update_odom(self, msg: Any) -> None:
        with self._lock:
            self._latest_odom = msg

    def has_minimum_sensors(self) -> bool:
        with self._lock:
            return (
                self._latest_image is not None
                and self._latest_imu is not None
                and self._latest_scan is not None
            )

    def tick_once(self, now_s: Optional[float] = None) -> Optional[tuple[int, dict[str, Any], dict[str, Any]]]:
        """Process current sensor snapshot, scale, apply faults, and post to SenseFusion."""
        with self._lock:
            img = self._latest_image
            imu = self._latest_imu
            scan = self._latest_scan
            odom = self._latest_odom

        if img is None or imu is None or scan is None:
            return None

        cur_t = time.monotonic() if now_s is None else float(now_s)
        if self._start_t is None:
            self._start_t = cur_t
        dt = (cur_t - self._last_tick_t) if self._last_tick_t is not None else (1.0 / self.rate_hz)
        self._last_tick_t = cur_t
        if dt > 1e-3:
            inst_hz = 1.0 / dt
            self._hz_ema = 0.25 * inst_hz + 0.75 * self._hz_ema

        if self.scripted_demo:
            transition = self.injector.set_scripted_time(cur_t - self._start_t)
            if transition:
                print(f"\n[GazeboBridge] {transition}")

        # Warm-start step=0 derivative states cleanly so first published frame has no artificial 0->moving jump
        if self._step == 0 and self.extractor._prev_min_range is None:
            self.extractor.extract_frame(img, imu, scan, odom, self._step, dt=dt)
        raw = self.extractor.extract_frame(img, imu, scan, odom, self._step, dt=dt)
        if self.passthrough_raw:
            feats = {
                "vision": raw.vision,
                "audio": raw.audio,
                "vibration_imu": raw.vibration_imu,
                "proximity_env": raw.proximity_env,
            }
        else:
            feats = self.calibrator.observe_and_scale(raw)
        faulted = self.injector.apply(feats, raw_blackout=raw.camera_blackout)
        ts_ms = int(time.time() * 1000)
        payload = self.injector.to_payload(
            faulted,
            timestamp_ms=ts_ms,
            source_id="gazebo_x500",
            source_label="GAZEBO X500 (ROS 2)",
            modality_origins=dict(DEFAULT_MODALITY_ORIGINS),
            passthrough_raw=self.passthrough_raw,
        )
        code, resp = self.poster.ingest(payload)

        stream_st = resp.get("stream_state", {}) if isinstance(resp, dict) else {}
        backend_fps = float(stream_st.get("fps_actual", 0.0) or 0.0)
        if backend_fps > 13.5:
            self._conflict_streak += 1
            if self._conflict_streak >= 3:
                self.rate_conflict_detected = True
                if self._step - self._last_conflict_warn_step >= 30:
                    self._last_conflict_warn_step = self._step
                    print(
                        f"\n[GazeboBridge][WARNING] RATE CONFLICT DETECTED (backend fps_actual={backend_fps:.1f} Hz > 13.5 Hz)!\n"
                        "  Another LIVE_EDGE source (usually an open Chrome Cockpit tab running useLiveEdgeCapture)\n"
                        "  is streaming alongside Gazebo (~20 Hz interleaved -> SNR_DEGRADED oscillation).\n"
                        "  -> Close normal Chrome Cockpit tabs or launch with ./sim/gazebo_bridge/run_gazebo_demo.sh --viewer"
                    )
        else:
            self._conflict_streak = 0

        if self.on_packet_fn is not None:
            self.on_packet_fn(payload, code, resp)
        else:
            self._print_hud(self._step, code, resp, faulted.active_faults)

        self._step += 1
        return code, payload, resp

    def _print_hud(
        self,
        step: int,
        http_code: int,
        resp: dict[str, Any],
        active_faults: dict[str, str],
    ) -> None:
        inf = resp.get("inference", {}) if isinstance(resp, dict) else {}
        st = resp.get("stream_state", {}) if isinstance(resp, dict) else {}
        gate = inf.get("operational_gate", "UNKNOWN")
        pred_lbl = inf.get("predicted_label", "?")
        integ = inf.get("epistemic_integrity")
        integ_str = f"{float(integ):3.0f}%" if integ is not None else " ?% "
        backend_fps = st.get("fps_actual")
        fps_str = f"{float(backend_fps):4.1f}" if backend_fps is not None else f"{self._hz_ema:4.1f}"
        statuses = inf.get("sensor_statuses", {})
        status_str = " ".join(
            f"{m[0].upper()}:{statuses.get(m, '?')[:3]}"
            for m in ("vision", "audio", "vibration_imu", "proximity_env")
        )
        if self.passthrough_raw:
            phase = "FAULT" if active_faults else "DRONE_GAZ"
        else:
            phase = (
                f"ANCHOR {int(self.calibrator.progress * 100):3d}%"
                if not self.calibrator.is_calibrated
                else ("FAULT" if active_faults else "OBSERVED")
            )
        fault_txt = ",".join(f"{k}={v}" for k, v in active_faults.items()) or "none"
        print(
            f"\r[GZ->{self.poster.endpoint}] step={step:04d} | {phase:<9} | "
            f"HTTP={http_code} | hz={fps_str} | int={integ_str} | {gate:<17} | {pred_lbl:<20} | "
            f"{status_str} | faults=[{fault_txt}]   ",
            end="",
            flush=True,
        )


def _start_keyboard_listener(injector: BridgeFaultInjector, stop_ev: threading.Event) -> Optional[threading.Thread]:
    """Listen on stdin / /dev/tty in cbreak mode (single keypress) with line-mode fallback."""
    tty_stream: Any = None
    close_stream = False
    is_tty = False

    if sys.stdin is not None and sys.stdin.isatty():
        tty_stream = sys.stdin
        is_tty = True
    else:
        try:
            tty_stream = open("/dev/tty", "r", encoding="utf-8", errors="ignore")
            close_stream = True
            is_tty = tty_stream.isatty()
        except OSError:
            tty_stream = sys.stdin if sys.stdin is not None else None
            is_tty = False

    if tty_stream is None:
        return None

    def _worker() -> None:
        import select

        fd = tty_stream.fileno()
        print(
            "\n[Keys] 1=VisionBlackout 2=IMUFreeze 3=IMUNoise "
            "4=Vision+1.5sBias 5=LidarDropout 6=AudioMute 0=RecoverAll q=Quit",
            flush=True,
        )
        if is_tty:
            import termios
            import tty

            old = termios.tcgetattr(fd)
            try:
                tty.setcbreak(fd)
                while not stop_ev.is_set():
                    r, _, _ = select.select([tty_stream], [], [], 0.15)
                    if not r:
                        continue
                    ch = tty_stream.read(1)
                    if not ch:
                        break
                    if ch.lower() == "q":
                        print("\n[GazeboBridge] Quit requested by user.", flush=True)
                        stop_ev.set()
                        break
                    if ch in BridgeFaultInjector.KEY_MAP:
                        msg = injector.apply_key(ch)
                        print(f"\n{msg}", flush=True)
            finally:
                termios.tcsetattr(fd, termios.TCSADRAIN, old)
                if close_stream:
                    tty_stream.close()
        else:
            # Non-TTY fallback: read Enter-terminated single-key lines cleanly
            try:
                while not stop_ev.is_set():
                    r, _, _ = select.select([fd], [], [], 0.15)
                    if not r:
                        continue
                    line = tty_stream.readline()
                    if not line:
                        break
                    ch = line.strip()
                    if not ch:
                        continue
                    if ch.lower() == "q":
                        print("\n[GazeboBridge] Quit requested by user.", flush=True)
                        stop_ev.set()
                        break
                    if ch[0] in BridgeFaultInjector.KEY_MAP:
                        msg = injector.apply_key(ch[0])
                        print(f"\n{msg}", flush=True)
            except (OSError, ValueError):
                pass
            finally:
                if close_stream:
                    tty_stream.close()

    th = threading.Thread(target=_worker, daemon=True)
    th.start()
    return th


def _run_ros2_loop(runner: SenseFusionBridgeRunner, args: argparse.Namespace, stop_ev: threading.Event) -> None:
    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, Imu, LaserScan

    pilot = KinematicSlalomPilot()

    class _SenseFusionRosBridgeNode(Node):
        def __init__(self) -> None:
            super().__init__("sensefusion_gazebo_bridge")
            self.cmd_pub = self.create_publisher(Twist, args.cmd_vel_topic, 10)
            self.create_subscription(Image, args.camera_topic, runner.update_image, qos_profile_sensor_data)
            self.create_subscription(Imu, args.imu_topic, runner.update_imu, qos_profile_sensor_data)
            self.create_subscription(LaserScan, args.scan_topic, runner.update_scan, qos_profile_sensor_data)
            self.create_subscription(Odometry, args.odom_topic, self._on_odom, qos_profile_sensor_data)

        def _on_odom(self, msg: Odometry) -> None:
            runner.update_odom(msg)
            if not args.no_pilot:
                cmd = pilot.compute_twist(msg)
                tw = Twist()
                tw.linear.x, tw.linear.y, tw.linear.z = cmd["linear"]
                tw.angular.x, tw.angular.y, tw.angular.z = cmd["angular"]
                self.cmd_pub.publish(tw)

    rclpy.init()
    node = _SenseFusionRosBridgeNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    print(
        f"[GazeboBridge] Subscribed to ROS 2 topics: camera={args.camera_topic}, "
        f"imu={args.imu_topic}, scan={args.scan_topic}, odom={args.odom_topic}"
    )

    period = 1.0 / max(1.0, args.rate_hz)
    sent = 0
    next_tick = time.monotonic()
    try:
        while rclpy.ok() and not stop_ev.is_set():
            now = time.monotonic()
            while now < next_tick and rclpy.ok() and not stop_ev.is_set():
                executor.spin_once(timeout_sec=min(0.01, max(0.0, next_tick - now)))
                now = time.monotonic()
            if not rclpy.ok() or stop_ev.is_set():
                break
            # Drain any remaining queued callbacks so camera/imu/scan/odom are all fresh
            for _ in range(16):
                if not rclpy.ok() or stop_ev.is_set():
                    break
                executor.spin_once(timeout_sec=0.0)
            res = runner.tick_once()
            next_tick = max(next_tick + period, time.monotonic())
            if res is not None:
                sent += 1
                if args.steps > 0 and sent >= args.steps:
                    break
    except Exception as exc:
        # Handle rclpy C-level context shutdown cleanly on SIGTERM/SIGINT
        if "context is not valid" not in str(exc) and "ExternalShutdown" not in type(exc).__name__:
            raise
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


def _run_mock_loop(runner: SenseFusionBridgeRunner, args: argparse.Namespace, stop_ev: threading.Event) -> None:
    mock_world = MockGazeboWorldGenerator()
    period = 1.0 / max(1.0, args.rate_hz)
    sent = 0
    print(f"[GazeboBridge] Running --mock Gazebo physics stream at {args.rate_hz:.1f} Hz...")
    while not stop_ev.is_set():
        t0 = time.monotonic()
        msgs = mock_world.next_messages(dt=period)
        runner.update_image(msgs["image"])
        runner.update_imu(msgs["imu"])
        runner.update_scan(msgs["scan"])
        runner.update_odom(msgs["odom"])
        res = runner.tick_once()
        if res is not None:
            sent += 1
            if args.steps > 0 and sent >= args.steps:
                break
        sleep_for = period - (time.monotonic() - t0)
        if sleep_for > 0:
            time.sleep(sleep_for)


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="SenseFusion ROS 2 Lyrical + Gazebo Jetty Live Sensor Bridge")
    p.add_argument("--backend-url", default="http://127.0.0.1:8000", help="FastAPI backend base URL")
    p.add_argument("--endpoint", default="/api/live/ingest", help="Target live ingestion path")
    p.add_argument("--rate-hz", type=float, default=10.0, help="Target post rate in Hz (default: 10.0)")
    p.add_argument("--camera-topic", default="/drone/camera", help="ROS 2 Image topic")
    p.add_argument("--imu-topic", default="/drone/imu", help="ROS 2 Imu topic")
    p.add_argument("--scan-topic", default="/drone/scan", help="ROS 2 LaserScan topic")
    p.add_argument("--odom-topic", default="/drone/odom", help="ROS 2 Odometry topic")
    p.add_argument("--cmd-vel-topic", default="/drone/cmd_vel", help="ROS 2 Twist cmd_vel topic")
    p.add_argument("--no-pilot", action="store_true", help="Disable slalom cmd_vel steering pilot")
    p.add_argument("--anchor-frames", type=int, default=20, help="Hover calibration frames on startup")
    p.add_argument("--street-compat", action="store_true", help="Force legacy street-domain HoverAnchorCalibrator scaling")
    p.add_argument("--fault", default=None, help="Optional initial fault key ('0'..'6')")
    p.add_argument("--scripted-demo", action="store_true", help="Run repeatable 45s demo fault cycle")
    p.add_argument("--mock", action="store_true", help="Run pure-Python synthetic Gazebo stream (no ROS 2 needed)")
    p.add_argument("--steps", type=int, default=0, help="Stop after N ticks (0 = run until Ctrl+C)")
    p.add_argument("--no-switch-mode", action="store_true", help="Do not switch backend to LIVE_EDGE on startup")
    return p


def _print_preflight_banner(backend_url: str, rate_hz: float) -> None:
    print(
        "\n========================================================================\n"
        f"  SenseFusion Gazebo Bridge ({rate_hz:.1f} Hz) -> {backend_url}\n"
        "  Audio Channel Tag : SYNTHETIC_ROTOR_RPM_PROXY (odom + IMU derived)\n"
        "  IMPORTANT (Avoid 20 Hz Browser/Gazebo Interleaving):\n"
        "    Close regular Chrome Cockpit tabs while Gazebo streams, OR launch:\n"
        "      ./sim/gazebo_bridge/run_gazebo_demo.sh --viewer\n"
        "    (If another LIVE_EDGE browser tab runs useLiveEdgeCapture at 10 Hz,\n"
        "     the backend sees 20.0 Hz and trips SNR_DEGRADED oscillation!)\n"
        "========================================================================"
    )


def main(argv: Optional[list[str]] = None) -> int:
    args = build_arg_parser().parse_args(argv)
    _print_preflight_banner(args.backend_url, args.rate_hz)
    poster = SenseFusionHttpPoster(args.backend_url, endpoint=args.endpoint)
    if not args.no_switch_mode:
        switched = poster.switch_to_live_edge()
        print(f"[GazeboBridge] Switch backend to LIVE_EDGE ({args.backend_url}): ok={switched}")

    use_raw = (not args.street_compat) and DRONE_STATS_PATH.exists()
    inj_stats = DRONE_STATS_PATH if use_raw else None
    injector = BridgeFaultInjector(stats_path=inj_stats)
    if args.fault is not None:
        print(injector.apply_key(args.fault))

    runner = SenseFusionBridgeRunner(
        poster=poster,
        calibrator=HoverAnchorCalibrator(anchor_frames=args.anchor_frames),
        injector=injector,
        rate_hz=args.rate_hz,
        scripted_demo=args.scripted_demo,
        passthrough_raw=use_raw,
    )

    stop_ev = threading.Event()
    _start_keyboard_listener(injector, stop_ev)
    try:
        if args.mock:
            _run_mock_loop(runner, args, stop_ev)
        else:
            _run_ros2_loop(runner, args, stop_ev)
    except KeyboardInterrupt:
        pass
    finally:
        stop_ev.set()
        print("\n[GazeboBridge] Stopped cleanly.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
