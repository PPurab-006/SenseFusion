"""Kinematic 6-DOF slalom/maneuver pilot and objective Gazebo hazard labeler."""

from __future__ import annotations

import math
import subprocess
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

DRONE_CLASS_NAMES: list[str] = [
    "CLEAR_FLIGHT",
    "OBSTACLE_AHEAD",
    "TIGHT_CORRIDOR",
    "COLLISION_IMMINENT",
    "TURBULENCE_INSTABILITY",
]


def _get(msg: Any, key: str, default: Any = None) -> Any:
    if isinstance(msg, Mapping):
        return msg.get(key, default)
    return getattr(msg, key, default)


def quat_to_rpy(x: float, y: float, z: float, w: float) -> tuple[float, float, float]:
    """Convert quaternion (x, y, z, w) to (roll, pitch, yaw) radians."""
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr_cosp, cosr_cosp)

    sinp = 2.0 * (w * y - z * x)
    if abs(sinp) >= 1.0:
        pitch = math.copysign(math.pi / 2.0, sinp)
    else:
        pitch = math.asin(sinp)

    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny_cosp, cosy_cosp)
    return roll, pitch, yaw


def yaw_to_quat(yaw: float) -> tuple[float, float, float, float]:
    half = 0.5 * yaw
    return 0.0, 0.0, math.sin(half), math.cos(half)


def wrap_angle(angle: float) -> float:
    return (angle + math.pi) % (2.0 * math.pi) - math.pi


def set_gazebo_model_pose(
    model_name: str,
    x: float,
    y: float,
    z: float,
    yaw: float,
    world_name: str = "drone_arena",
) -> bool:
    """Teleport model kinematically between episodes via Gazebo UserCommands set_pose."""
    qx, qy, qz, qw = yaw_to_quat(yaw)
    req = (
        f'name: "{model_name}" '
        f"position {{ x: {x:.4f} y: {y:.4f} z: {z:.4f} }} "
        f"orientation {{ x: {qx:.6f} y: {qy:.6f} z: {qz:.6f} w: {qw:.6f} }}"
    )
    cmd = [
        "gz",
        "service",
        "-s",
        f"/world/{world_name}/set_pose",
        "--reqtype",
        "gz.msgs.Pose",
        "--reptype",
        "gz.msgs.Boolean",
        "--timeout",
        "2000",
        "--req",
        req,
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return res.returncode == 0


@dataclass
class ScanGeometry:
    min_fwd: float
    left_clear: float
    right_clear: float
    closing_vel: float


def compute_scan_geometry(
    scan_msg: Any,
    prev_min_fwd: Optional[float],
    dt: float = 0.1,
) -> ScanGeometry:
    ranges_raw = _get(scan_msg, "ranges", None)
    if ranges_raw is None:
        return ScanGeometry(min_fwd=15.0, left_clear=15.0, right_clear=15.0, closing_vel=0.0)

    arr = np.asarray(list(ranges_raw), dtype=np.float64)
    rmin = float(_get(scan_msg, "range_min", 0.2) or 0.2)
    rmax = float(_get(scan_msg, "range_max", 15.0) or 15.0)
    cleaned = np.where(np.isfinite(arr), np.clip(arr, rmin, rmax), rmax)
    n = len(cleaned)
    if n < 6:
        val = float(np.min(cleaned)) if n > 0 else rmax
        return ScanGeometry(min_fwd=val, left_clear=val, right_clear=val, closing_vel=0.0)

    # Forward +-30 deg cone ([n/3 : 2n/3]), right sector ([0 : n/3]), left sector ([2n/3 : n])
    q0, q1 = n // 3, (2 * n) // 3
    fwd = cleaned[q0:q1]
    right = cleaned[:q0]
    left = cleaned[q1:]

    min_fwd = float(np.percentile(fwd, 5))
    left_clear = float(np.percentile(left, 15))
    right_clear = float(np.percentile(right, 15))
    closing_vel = 0.0 if prev_min_fwd is None else float((prev_min_fwd - min_fwd) / max(dt, 1e-3))
    return ScanGeometry(
        min_fwd=min_fwd,
        left_clear=left_clear,
        right_clear=right_clear,
        closing_vel=closing_vel,
    )


def classify_gazebo_frame(
    scan_geom: ScanGeometry,
    imu_vec: Sequence[float],
    imu_msg: Any,
) -> int:
    """Objective geometry+physics classifier returning 0..4 drone hazard class."""
    av = _get(imu_msg, "angular_velocity", None)
    wx = float(_get(av, "x", 0.0) if av is not None else 0.0)
    wy = float(_get(av, "y", 0.0) if av is not None else 0.0)
    wz = float(_get(av, "z", 0.0) if av is not None else 0.0)
    gyro_mag = math.sqrt(wx * wx + wy * wy + wz * wz)
    roll_pitch_rate = math.hypot(wx, wy)
    jerk_norm = float(imu_vec[1]) if len(imu_vec) > 1 else 0.0

    # 4: TURBULENCE_INSTABILITY
    if roll_pitch_rate > 0.16 or gyro_mag > 0.72 or jerk_norm > 6.5:
        return 4

    # 3: COLLISION_IMMINENT
    if scan_geom.min_fwd < 1.80 or (scan_geom.min_fwd < 2.45 and scan_geom.closing_vel > 1.25):
        return 3

    # 2: TIGHT_CORRIDOR
    if scan_geom.left_clear < 2.20 and scan_geom.right_clear < 2.20:
        return 2

    # 1: OBSTACLE_AHEAD
    if scan_geom.min_fwd <= 3.50:
        return 1

    # 0: CLEAR_FLIGHT
    return 0


class KinematicSlalomPilot:
    """Computes bounded upright Twist commands (/drone/cmd_vel) from Odometry + waypoints."""

    DEFAULT_WAYPOINTS: tuple[tuple[float, float], ...] = (
        (-6.2, 0.0),
        (-3.2, 0.0),
        (0.0, 0.0),
        (3.2, 0.0),
        (6.4, 0.0),
        (6.8, -2.5),
        (4.2, -4.0),
        (0.0, -4.2),
        (-4.2, -4.0),
        (-6.8, -2.5),
    )

    def __init__(
        self,
        waypoints: Optional[Sequence[tuple[float, float]]] = None,
        cruise_speed: float = 1.45,
        target_z: float = 1.62,
        loop: bool = True,
        turbulence: bool = False,
        seed: int = 100,
    ) -> None:
        self.waypoints = list(waypoints or self.DEFAULT_WAYPOINTS)
        self.cruise_speed = float(cruise_speed)
        self.target_z = float(target_z)
        self.loop = loop
        self.turbulence = turbulence
        self.wp_idx = 0
        self._step = 0
        self._rng = np.random.default_rng(seed)

    def reset(
        self,
        waypoints: Sequence[tuple[float, float]],
        cruise_speed: float = 1.45,
        target_z: float = 1.62,
        loop: bool = True,
        turbulence: bool = False,
        seed: int = 100,
    ) -> None:
        self.waypoints = list(waypoints)
        self.cruise_speed = float(cruise_speed)
        self.target_z = float(target_z)
        self.loop = loop
        self.turbulence = turbulence
        self.wp_idx = 0
        self._step = 0
        self._rng = np.random.default_rng(seed)

    def compute_twist(self, odom_msg: Any) -> dict[str, tuple[float, float, float]]:
        """Return {'linear': (vx, vy, vz), 'angular': (wx, wy, wz)} in body frame."""
        pose = _get(_get(odom_msg, "pose", None), "pose", None)
        pos = _get(pose, "position", None)
        ori = _get(pose, "orientation", None)
        x = float(_get(pos, "x", 0.0) or 0.0)
        y = float(_get(pos, "y", 0.0) or 0.0)
        z = float(_get(pos, "z", self.target_z) or self.target_z)

        qx = float(_get(ori, "x", 0.0) or 0.0)
        qy = float(_get(ori, "y", 0.0) or 0.0)
        qz = float(_get(ori, "z", 0.0) or 0.0)
        qw = float(_get(ori, "w", 1.0) or 1.0)
        roll, pitch, yaw = quat_to_rpy(qx, qy, qz, qw)

        tx, ty = self.waypoints[self.wp_idx]
        dist = math.hypot(tx - x, ty - y)
        if dist < 0.75:
            if self.wp_idx + 1 < len(self.waypoints):
                self.wp_idx += 1
            elif self.loop:
                self.wp_idx = 0
            tx, ty = self.waypoints[self.wp_idx]
            dist = math.hypot(tx - x, ty - y)

        desired_yaw = math.atan2(ty - y, tx - x)
        yaw_err = wrap_angle(desired_yaw - yaw)
        wz = float(np.clip(2.0 * yaw_err, -1.1, 1.1))

        # Keep linear velocity modulated smoothly on sharp turns
        turn_scale = max(0.45, math.cos(min(abs(yaw_err), 1.2)))
        vx = float(self.cruise_speed * turn_scale)

        # Gentle kinematic altitude hold & level-keeper within z in [1.5, 1.9], |roll/pitch| < 0.15
        z_ref = self.target_z
        wx = float(np.clip(-3.2 * roll, -0.45, 0.45))
        wy = float(np.clip(-3.2 * pitch, -0.45, 0.45))

        if self.turbulence:
            # Bounded oscillatory gust: stays upright (|roll|,|pitch| < 0.13) while strongly exciting IMU
            ph = self._step * 0.65
            target_r = 0.095 * math.sin(ph)
            target_p = 0.095 * math.cos(ph * 1.15)
            z_ref = self.target_z + 0.12 * math.sin(ph * 0.8)
            wx = float(np.clip(3.0 * (target_r - roll) + 0.25 * math.sin(ph * 1.9), -0.45, 0.45))
            wy = float(np.clip(3.0 * (target_p - pitch) + 0.25 * math.cos(ph * 2.1), -0.45, 0.45))
            wz = float(np.clip(wz + 0.65 * math.sin(ph * 1.3), -1.35, 1.35))
            vx = float(max(0.6, vx + 0.35 * math.sin(ph * 1.5)))

        vz = float(np.clip(2.0 * (z_ref - z), -0.45, 0.45))
        self._step += 1
        return {"linear": (vx, 0.0, vz), "angular": (wx, wy, wz)}
