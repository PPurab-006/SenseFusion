"""Headless Gazebo Jetty (10.5.0) + ROS 2 dataset collector across 30 distinct episodes.

Collects raw 4x6D physical features (Vision, IMU, Lidar Proximity, and explicitly labeled
SYNTHETIC_ROTOR_RPM_PROXY Audio) at 10 Hz with strict episode-level Train (0-17), Cal (18-23),
and Held-Out Test (24-29) splits saved to `sim/gazebo_bridge/data/gazebo_episodes.npz`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from sim.gazebo_bridge.features import GazeboFeatureExtractor, SYNTHETIC_AUDIO_TAG  # noqa: E402
from sim.gazebo_bridge.pilot import (  # noqa: E402
    DRONE_CLASS_NAMES,
    KinematicSlalomPilot,
    classify_gazebo_frame,
    compute_scan_geometry,
    quat_to_rpy,
    set_gazebo_model_pose,
)

DEFAULT_OUT_PATH = Path(__file__).resolve().parent / "data" / "gazebo_episodes.npz"
DEFAULT_WORLD_PATH = Path(__file__).resolve().parent / "worlds" / "drone_arena.sdf"
PX4_MODELS_DIR = Path(
    os.environ.get(
        "PX4_MODELS_DIR",
        str(Path.home() / "PX4-Autopilot" / "Tools" / "simulation" / "gz" / "models"),
    )
)


@dataclass(frozen=True)
class EpisodeTemplate:
    name: str
    start_x: float
    start_y: float
    start_z: float
    start_yaw: float
    cruise_speed: float
    turbulence: bool
    waypoints: tuple[tuple[float, float], ...]


TEMPLATES: tuple[EpisodeTemplate, ...] = (
    EpisodeTemplate(
        name="wide_clear_south",
        start_x=-7.0,
        start_y=-4.7,
        start_z=1.62,
        start_yaw=0.05,
        cruise_speed=1.40,
        turbulence=False,
        waypoints=((-2.5, -4.7), (2.5, -4.6), (7.2, -3.8), (6.5, -5.2), (-5.5, -5.0)),
    ),
    EpisodeTemplate(
        name="pillar_approach_weave",
        start_x=-5.2,
        start_y=-2.2,
        start_z=1.60,
        start_yaw=0.10,
        cruise_speed=1.20,
        turbulence=False,
        waypoints=((-2.4, -0.6), (0.0, -2.0), (2.2, -0.4), (0.0, 2.0), (-2.2, 0.4), (2.0, -0.4)),
    ),
    EpisodeTemplate(
        name="corridor_archway_pass",
        start_x=-6.2,
        start_y=0.0,
        start_z=1.60,
        start_yaw=0.0,
        cruise_speed=1.15,
        turbulence=False,
        waypoints=((-4.6, 0.0), (-2.0, 0.0), (2.0, 0.0), (4.6, 0.0), (2.0, 0.1), (-2.0, -0.1), (-4.6, 0.0)),
    ),
    EpisodeTemplate(
        name="collision_swoop_east",
        start_x=-0.4,
        start_y=-4.4,
        start_z=1.62,
        start_yaw=0.82,
        cruise_speed=1.55,
        turbulence=False,
        waypoints=((1.4, -2.8), (2.0, -1.9), (4.5, -2.5), (6.8, -0.5), (5.5, 2.2)),
    ),
    EpisodeTemplate(
        name="collision_swoop_west",
        start_x=0.4,
        start_y=0.4,
        start_z=1.62,
        start_yaw=2.45,
        cruise_speed=1.50,
        turbulence=False,
        waypoints=((-1.3, 1.5), (-2.0, 2.1), (-4.4, 2.0), (-6.8, 1.0), (-6.2, -3.2)),
    ),
    EpisodeTemplate(
        name="turbulence_gust_loop",
        start_x=-4.6,
        start_y=-3.8,
        start_z=1.65,
        start_yaw=0.05,
        cruise_speed=1.35,
        turbulence=True,
        waypoints=((0.0, -3.8), (4.6, -3.5), (6.2, -0.8), (3.5, 2.6), (-3.5, 3.0)),
    ),
)


def split_for_episode(ep_id: int) -> str:
    if ep_id < 18:
        return "train"
    if ep_id < 24:
        return "cal"
    return "test"


def _build_worker_env(gz_partition: str, ros_domain_id: int) -> dict[str, str]:
    env = os.environ.copy()
    env["GZ_PARTITION"] = gz_partition
    env["ROS_DOMAIN_ID"] = str(ros_domain_id)
    if PX4_MODELS_DIR.exists():
        prev = env.get("GZ_SIM_RESOURCE_PATH", "")
        env["GZ_SIM_RESOURCE_PATH"] = f"{PX4_MODELS_DIR}:{prev}" if prev else str(PX4_MODELS_DIR)
    return env


def _collect_episode_chunk(
    episode_ids: list[int],
    frames_per_ep: int,
    worker_idx: int,
    world_path: str,
) -> dict[str, Any]:
    """Run one isolated Gazebo + ros_gz_bridge + rclpy worker for a chunk of episodes."""
    gz_part = f"sf_collect_{worker_idx}"
    ros_dom = 61 + worker_idx
    os.environ["GZ_PARTITION"] = gz_part
    os.environ["ROS_DOMAIN_ID"] = str(ros_dom)
    worker_env = _build_worker_env(gz_part, ros_dom)

    gz_log = open(f"/tmp/sf_collect_gz_{worker_idx}.log", "w", encoding="utf-8")
    bridge_log = open(f"/tmp/sf_collect_bridge_{worker_idx}.log", "w", encoding="utf-8")

    gz_proc = subprocess.Popen(
        ["gz", "sim", "-r", "-s", world_path],
        env=worker_env,
        stdout=gz_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    bridge_proc = subprocess.Popen(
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
        env=worker_env,
        stdout=bridge_log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )

    import rclpy
    from geometry_msgs.msg import Twist
    from nav_msgs.msg import Odometry
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, Imu, LaserScan

    rclpy.init()

    class _CollectorNode(Node):
        def __init__(self) -> None:
            super().__init__(f"sensefusion_collector_{worker_idx}")
            self.latest_img: Any = None
            self.latest_imu: Any = None
            self.latest_scan: Any = None
            self.latest_odom: Any = None
            self.cmd_pub = self.create_publisher(Twist, "/drone/cmd_vel", 10)
            self.create_subscription(Image, "/drone/camera", self._on_img, qos_profile_sensor_data)
            self.create_subscription(Imu, "/drone/imu", self._on_imu, qos_profile_sensor_data)
            self.create_subscription(LaserScan, "/drone/scan", self._on_scan, qos_profile_sensor_data)
            self.create_subscription(Odometry, "/drone/odom", self._on_odom, qos_profile_sensor_data)

        def _on_img(self, msg: Image) -> None:
            self.latest_img = msg

        def _on_imu(self, msg: Imu) -> None:
            self.latest_imu = msg

        def _on_scan(self, msg: LaserScan) -> None:
            self.latest_scan = msg

        def _on_odom(self, msg: Odometry) -> None:
            self.latest_odom = msg

        def ready(self) -> bool:
            return (
                self.latest_img is not None
                and self.latest_imu is not None
                and self.latest_scan is not None
                and self.latest_odom is not None
            )

        def publish_cmd(self, cmd: dict[str, tuple[float, float, float]]) -> None:
            msg = Twist()
            msg.linear.x, msg.linear.y, msg.linear.z = cmd["linear"]
            msg.angular.x, msg.angular.y, msg.angular.z = cmd["angular"]
            self.cmd_pub.publish(msg)

    node = _CollectorNode()
    executor = SingleThreadedExecutor()
    executor.add_node(node)

    rows_v: list[list[float]] = []
    rows_a: list[list[float]] = []
    rows_i: list[list[float]] = []
    rows_p: list[list[float]] = []
    rows_y: list[int] = []
    rows_ep: list[int] = []
    rows_split: list[str] = []

    try:
        # Wait for simulation topics to become active
        t_wait = time.monotonic() + 20.0
        while time.monotonic() < t_wait and not node.ready():
            executor.spin_once(timeout_sec=0.05)
        if not node.ready():
            raise RuntimeError(f"Worker {worker_idx} timed out waiting for Gazebo ROS 2 topics")

        pilot = KinematicSlalomPilot()

        for ep_id in episode_ids:
            rng = np.random.default_rng(7000 + ep_id)
            tpl = TEMPLATES[ep_id % len(TEMPLATES)]
            split_name = split_for_episode(ep_id)

            sx = tpl.start_x + float(rng.uniform(-0.35, 0.35))
            sy = tpl.start_y + float(rng.uniform(-0.25, 0.25))
            syaw = tpl.start_yaw + float(rng.uniform(-0.12, 0.12))
            speed = tpl.cruise_speed + float(rng.uniform(-0.12, 0.12))

            # Reset kinematic drone pose & settle 0.4s
            set_gazebo_model_pose("sensefusion_drone", sx, sy, tpl.start_z, syaw)
            pilot.reset(
                waypoints=tpl.waypoints,
                cruise_speed=speed,
                target_z=tpl.start_z,
                loop=True,
                turbulence=tpl.turbulence,
                seed=7000 + ep_id,
            )
            extractor = GazeboFeatureExtractor(nominal_dt=0.1, ema_alpha=0.45)

            settle_end = time.monotonic() + 0.45
            while time.monotonic() < settle_end:
                executor.spin_once(timeout_sec=0.02)
                if node.latest_odom is not None:
                    node.publish_cmd({"linear": (0.8, 0.0, 0.0), "angular": (0.0, 0.0, 0.0)})

            prev_fwd: Optional[float] = None
            next_tick = time.monotonic()
            for step in range(frames_per_ep):
                now = time.monotonic()
                while now < next_tick:
                    executor.spin_once(timeout_sec=min(0.01, max(0.0, next_tick - now)))
                    now = time.monotonic()
                for _ in range(16):
                    executor.spin_once(timeout_sec=0.0)

                odom_msg = node.latest_odom
                scan_msg = node.latest_scan
                imu_msg = node.latest_imu
                img_msg = node.latest_img

                # Sanity-enforce upright flight bounds (skip if briefly settling)
                pose = odom_msg.pose.pose
                r, p, _ = quat_to_rpy(pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w)
                assert abs(r) < 0.22 and abs(p) < 0.22, f"Ep {ep_id} tipped! roll={r:.3f}, pitch={p:.3f}"

                cmd = pilot.compute_twist(odom_msg)
                node.publish_cmd(cmd)

                raw = extractor.extract_frame(img_msg, imu_msg, scan_msg, odom_msg, step=step, dt=0.1)
                geom = compute_scan_geometry(scan_msg, prev_fwd, dt=0.1)
                prev_fwd = geom.min_fwd
                label = classify_gazebo_frame(geom, raw.vibration_imu, imu_msg)

                rows_v.append(raw.vision)
                rows_a.append(raw.audio)
                rows_i.append(raw.vibration_imu)
                rows_p.append(raw.proximity_env)
                rows_y.append(int(label))
                rows_ep.append(int(ep_id))
                rows_split.append(split_name)

                next_tick = max(next_tick + 0.1, time.monotonic())

            print(
                f"[Worker {worker_idx}] ep={ep_id:02d} ({split_name:<5} | {tpl.name:<22}) "
                f"frames={frames_per_ep} done.",
                flush=True,
            )
    finally:
        executor.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
        for proc in (bridge_proc, gz_proc):
            try:
                os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                proc.wait(timeout=4)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass
        gz_log.close()
        bridge_log.close()

    return {
        "vision": rows_v,
        "audio": rows_a,
        "vibration_imu": rows_i,
        "proximity_env": rows_p,
        "y": rows_y,
        "episode_id": rows_ep,
        "split": rows_split,
    }


def _run_worker_subproc(chunk: list[int], frames_per_ep: int, worker_idx: int, world_path: str) -> Path:
    """Spawn each worker in its own fresh process so rclpy + GZ_PARTITION are cleanly isolated."""
    tmp_npz = Path(f"/tmp/sf_worker_{worker_idx}.npz")
    script = f"""
import numpy as np
from sim.gazebo_bridge.collect_drone_dataset import _collect_episode_chunk
res = _collect_episode_chunk({chunk!r}, {frames_per_ep}, {worker_idx}, {world_path!r})
np.savez(
    {str(tmp_npz)!r},
    vision=np.asarray(res["vision"], dtype=np.float32),
    audio=np.asarray(res["audio"], dtype=np.float32),
    vibration_imu=np.asarray(res["vibration_imu"], dtype=np.float32),
    proximity_env=np.asarray(res["proximity_env"], dtype=np.float32),
    y=np.asarray(res["y"], dtype=np.int64),
    episode_id=np.asarray(res["episode_id"], dtype=np.int64),
    split=np.asarray(res["split"]),
)
"""
    env = _build_worker_env(f"sf_collect_{worker_idx}", 61 + worker_idx)
    subprocess.run([sys.executable, "-c", script], cwd=str(PROJECT_ROOT), env=env, check=True)
    return tmp_npz


def collect_all(
    num_episodes: int = 30,
    frames_per_ep: int = 105,
    workers: int = 2,
    out_path: Path = DEFAULT_OUT_PATH,
    world_path: Path = DEFAULT_WORLD_PATH,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    all_eps = list(range(num_episodes))

    if workers <= 1:
        res = _collect_episode_chunk(all_eps, frames_per_ep, 0, str(world_path))
        vision = np.asarray(res["vision"], dtype=np.float32)
        audio = np.asarray(res["audio"], dtype=np.float32)
        imu = np.asarray(res["vibration_imu"], dtype=np.float32)
        prox = np.asarray(res["proximity_env"], dtype=np.float32)
        y = np.asarray(res["y"], dtype=np.int64)
        ep_ids = np.asarray(res["episode_id"], dtype=np.int64)
        splits = np.asarray(res["split"])
    else:
        chunks = [all_eps[i::workers] for i in range(workers)]
        with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
            futs = [
                pool.submit(_run_worker_subproc, ch, frames_per_ep, idx, str(world_path))
                for idx, ch in enumerate(chunks)
            ]
            paths = [f.result() for f in futs]

        parts = [np.load(p, allow_pickle=False) for p in paths]
        vision = np.concatenate([p["vision"] for p in parts], axis=0)
        audio = np.concatenate([p["audio"] for p in parts], axis=0)
        imu = np.concatenate([p["vibration_imu"] for p in parts], axis=0)
        prox = np.concatenate([p["proximity_env"] for p in parts], axis=0)
        y = np.concatenate([p["y"] for p in parts], axis=0)
        ep_ids = np.concatenate([p["episode_id"] for p in parts], axis=0)
        splits = np.concatenate([p["split"] for p in parts], axis=0)

    # Sort deterministically by episode_id preserving per-episode chronological order
    order = np.argsort(ep_ids, kind="stable")
    vision = vision[order]
    audio = audio[order]
    imu = imu[order]
    prox = prox[order]
    y = y[order]
    ep_ids = ep_ids[order]
    splits = splits[order]

    # Strict zero-leakage assertions across episode splits
    train_eps = set(int(e) for e in ep_ids[splits == "train"])
    cal_eps = set(int(e) for e in ep_ids[splits == "cal"])
    test_eps = set(int(e) for e in ep_ids[splits == "test"])
    assert train_eps.isdisjoint(cal_eps), "Leakage between train and cal episodes!"
    assert train_eps.isdisjoint(test_eps), "Leakage between train and test episodes!"
    assert cal_eps.isdisjoint(test_eps), "Leakage between cal and test episodes!"

    summary: dict[str, dict[str, int]] = {}
    for sp in ("train", "cal", "test"):
        m = splits == sp
        counts = {DRONE_CLASS_NAMES[c]: int(np.sum(y[m] == c)) for c in range(len(DRONE_CLASS_NAMES))}
        summary[sp] = counts
        for c in range(len(DRONE_CLASS_NAMES)):
            assert int(np.sum(y[m] == c)) > 0, (
                f"Class {c} ({DRONE_CLASS_NAMES[c]}) missing in split '{sp}'! Counts: {counts}"
            )

    np.savez(
        out_path,
        vision=vision,
        audio=audio,
        vibration_imu=imu,
        proximity_env=prox,
        y=y,
        episode_id=ep_ids,
        split=splits,
        class_names=np.asarray(DRONE_CLASS_NAMES),
        audio_source_tag=np.asarray(SYNTHETIC_AUDIO_TAG),
    )
    print("\n=== DATASET COLLECTION SUMMARY ===")
    print(json.dumps({"total_frames": int(len(y)), "splits": summary, "saved_to": str(out_path)}, indent=2))
    return out_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect 30-episode Gazebo drone hazard dataset")
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--frames-per-ep", type=int, default=105)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_PATH)
    args = parser.parse_args()
    collect_all(
        num_episodes=args.episodes,
        frames_per_ep=args.frames_per_ep,
        workers=args.workers,
        out_path=args.out,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
