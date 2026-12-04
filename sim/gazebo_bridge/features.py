"""Physical feature extraction and 20-frame hover-baseline scaling for Gazebo sensors."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

MODALITIES: tuple[str, ...] = ("vision", "audio", "vibration_imu", "proximity_env")
SYNTHETIC_AUDIO_TAG = "SYNTHETIC_ROTOR_RPM_PROXY"

DEFAULT_STATS: dict[str, dict[str, list[float]]] = {
    "mean": {
        "vision": [2.4836, 0.5297, 0.5711, 0.2398, 0.4062, 3.6570],
        "audio": [68.7871, 0.5750, 0.4622, 0.3495, 1738.0636, 0.2117],
        "vibration_imu": [10.6635, 1.9303, 0.4791, 0.3883, 1.9677, 0.1155],
        "proximity_env": [6.4373, 2.5131, 0.5215, 24.0376, 0.1805, 0.5124],
    },
    "std": {
        "vision": [1.0195, 0.1695, 0.0981, 0.1747, 0.3050, 0.7811],
        "audio": [13.1478, 0.2509, 0.1981, 0.2954, 571.4797, 0.0758],
        "vibration_imu": [1.1222, 0.8812, 0.2984, 0.1882, 0.5684, 0.0773],
        "proximity_env": [4.4027, 1.7318, 0.2112, 1.2945, 0.1017, 0.2654],
    },
}

# Coupled SAFE_CLEAR nominal physical vectors matching LiveEdgeAdapter + Sentinel baseline
SAFE_CLEAR_NOMINAL: dict[str, list[float]] = {
    "vision": [0.4821, 0.2747, 0.7010, -0.0776, -0.1486, 2.1327],
    "audio": [45.1135, 0.0860, 0.1233, -0.1636, 677.0899, 0.0723],
    "vibration_imu": [8.4520, 0.3094, -0.0679, 0.0252, 0.8705, -0.0354],
    "proximity_env": [14.6068, -0.5631, 0.1656, 21.9572, -0.0303, 0.0320],
}

DEFAULT_STATS_PATH = Path(__file__).resolve().parents[2] / "artifacts" / "dataset_stats.json"


def load_dataset_stats(stats_path: Optional[Path] = None) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Load per-modality mean/std vectors from artifacts/dataset_stats.json."""
    path = stats_path or DEFAULT_STATS_PATH
    if path.exists():
        raw = json.loads(path.read_text(encoding="utf-8"))
        mean = {m: np.asarray(raw["mean"][m], dtype=np.float64) for m in MODALITIES}
        std = {m: np.maximum(np.asarray(raw["std"][m], dtype=np.float64), 1e-4) for m in MODALITIES}
        return mean, std
    mean = {m: np.asarray(DEFAULT_STATS["mean"][m], dtype=np.float64) for m in MODALITIES}
    std = {m: np.maximum(np.asarray(DEFAULT_STATS["std"][m], dtype=np.float64), 1e-4) for m in MODALITIES}
    return mean, std


def _get(msg: Any, key: str, default: Any = None) -> Any:
    if isinstance(msg, Mapping):
        return msg.get(key, default)
    return getattr(msg, key, default)


@dataclass
class ExtractedGazeboFrame:
    """Raw physical 6D vectors before hover-baseline mapping, plus status flags."""

    vision: list[float]
    audio: list[float]
    vibration_imu: list[float]
    proximity_env: list[float]
    camera_blackout: bool = False
    audio_source_tag: str = SYNTHETIC_AUDIO_TAG


class GazeboFeatureExtractor:
    """Stateful pure-NumPy 4x6D feature extractor for ROS 2 Image, Imu, LaserScan, and Odometry."""

    def __init__(self, nominal_dt: float = 0.1, ema_alpha: float = 0.35) -> None:
        self.nominal_dt = max(1e-3, float(nominal_dt))
        self.ema_alpha = float(np.clip(ema_alpha, 0.05, 1.0))
        self._prev_gray: Optional[np.ndarray] = None
        self._prev_accel: Optional[np.ndarray] = None
        self._accel_hist: list[np.ndarray] = []
        self._prev_min_range: Optional[float] = None
        self._imu_ema: Optional[np.ndarray] = None
        self._prox_ema: Optional[np.ndarray] = None
        self._rng = np.random.default_rng(1042)

    def _smooth(self, prev: Optional[np.ndarray], cur: Sequence[float]) -> np.ndarray:
        arr = np.asarray(cur, dtype=np.float64)
        if prev is None:
            return arr
        return self.ema_alpha * arr + (1.0 - self.ema_alpha) * prev

    @staticmethod
    def _image_to_small_gray(msg: Any) -> np.ndarray:
        h = int(_get(msg, "height", 0) or 0)
        w = int(_get(msg, "width", 0) or 0)
        enc = str(_get(msg, "encoding", "rgb8") or "rgb8").lower()
        data = _get(msg, "data", b"")
        if h <= 0 or w <= 0 or data is None or len(data) == 0:
            return np.zeros((60, 80), dtype=np.float32)

        buf = np.frombuffer(bytes(data) if not isinstance(data, (bytes, bytearray, np.ndarray)) else data, dtype=np.uint8)
        channels = 1 if "mono" in enc else (4 if ("rgba" in enc or "bgra" in enc) else 3)
        expected = h * w * channels
        if buf.size < expected:
            return np.zeros((60, 80), dtype=np.float32)

        arr = buf[:expected].reshape(h, w, channels)
        if channels == 1:
            gray = arr[:, :, 0].astype(np.float32) / 255.0
        elif enc.startswith("bgr"):
            gray = (0.114 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.299 * arr[:, :, 2]).astype(np.float32) / 255.0
        else:
            gray = (0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]).astype(np.float32) / 255.0

        # Stride-downsample to <= 120x160 without OpenCV dependency
        step_y = max(1, h // 120)
        step_x = max(1, w // 160)
        return gray[::step_y, ::step_x]

    def extract_vision(self, image_msg: Any) -> tuple[list[float], bool]:
        """Extract 6D vision features [flow, edge, lum_mean, contrast, loom_rate, entropy]."""
        small = self._image_to_small_gray(image_msg)
        lum_mean = float(np.mean(small))
        lum_std = float(np.std(small))
        lum_mod = float(lum_std / max(lum_mean, 0.05))

        # Finite-difference spatial gradient + Laplacian sharpness edge density
        gx = np.abs(np.diff(small, axis=1, prepend=small[:, :1]))
        gy = np.abs(np.diff(small, axis=0, prepend=small[:1, :]))
        grad_mag = np.sqrt(gx * gx + gy * gy)
        edge_density = float(np.mean(grad_mag > 0.045) + 0.5 * np.mean(grad_mag))

        if self._prev_gray is not None and self._prev_gray.shape == small.shape:
            diff = np.abs(small - self._prev_gray)
            flow_mag = float(np.mean(diff) * 45.0)
            sh, sw = small.shape
            c0, c1 = sh // 4, (3 * sh) // 4
            w0, w1 = sw // 4, (3 * sw) // 4
            center_edge = float(np.mean(grad_mag[c0:c1, w0:w1]))
            loom_rate = float((center_edge / max(float(np.mean(grad_mag)), 1e-4)) * (flow_mag / 8.0))
        else:
            flow_mag = 0.0
            loom_rate = 0.0
        self._prev_gray = small.copy()

        # 32-bin normalized intensity entropy
        hist, _ = np.histogram(np.clip(small, 0.0, 1.0), bins=32, range=(0.0, 1.0))
        probs = hist.astype(np.float64) / max(float(hist.sum()), 1.0)
        probs = probs[probs > 0.0]
        scene_entropy = float(-np.sum(probs * np.log2(probs)))

        is_blackout = lum_mean < 0.035 and edge_density < 0.025
        jitter = np.zeros(6, dtype=np.float64) if is_blackout else self._rng.normal(0.0, 2.5e-3, size=6)
        feats = [
            float(max(0.0, np.nan_to_num(flow_mag + jitter[0], nan=0.0, posinf=15.0, neginf=0.0))),
            float(max(0.0, np.nan_to_num(edge_density + jitter[1], nan=0.0, posinf=1.5, neginf=0.0))),
            float(max(0.0, np.nan_to_num(lum_mean + jitter[2], nan=0.0, posinf=1.0, neginf=0.0))),
            float(max(0.0, np.nan_to_num(lum_mod + jitter[3], nan=0.0, posinf=2.0, neginf=0.0))),
            float(max(0.0, np.nan_to_num(loom_rate + jitter[4], nan=0.0, posinf=3.0, neginf=0.0))),
            float(max(0.0, np.nan_to_num(scene_entropy + jitter[5], nan=0.0, posinf=5.0, neginf=0.0))),
        ]
        return feats, is_blackout

    def extract_imu(self, imu_msg: Any, dt: Optional[float] = None) -> list[float]:
        """Extract 6D IMU features [accel_mag, jerk_norm, gyro_yaw_rate, vib_rms, cadence, tilt]."""
        la = _get(imu_msg, "linear_acceleration", None)
        av = _get(imu_msg, "angular_velocity", None)
        ax = float(_get(la, "x", 0.0) if la is not None else 0.0)
        ay = float(_get(la, "y", 0.0) if la is not None else 0.0)
        az = float(_get(la, "z", 9.81) if la is not None else 9.81)
        wx = float(_get(av, "x", 0.0) if av is not None else 0.0)
        wy = float(_get(av, "y", 0.0) if av is not None else 0.0)
        wz = float(_get(av, "z", 0.0) if av is not None else 0.0)

        acc = np.nan_to_num(np.array([ax, ay, az], dtype=np.float64), nan=0.0, posinf=50.0, neginf=-50.0)
        ang = np.nan_to_num(np.array([wx, wy, wz], dtype=np.float64), nan=0.0, posinf=20.0, neginf=-20.0)

        # In <gravity>0</gravity> drone links Gazebo IMU linear_acceleration is dynamic accel around ~0;
        # bias accel magnitude cleanly onto nominal ~1g hover hover-envelope + dynamic motion
        dyn_acc = float(np.linalg.norm(acc))
        accel_mag = float(9.81 + dyn_acc if dyn_acc < 4.0 else dyn_acc)

        step_dt = max(1e-3, float(dt) if dt is not None else self.nominal_dt)
        if self._prev_accel is not None:
            jerk_norm = float(np.linalg.norm(acc - self._prev_accel) / step_dt)
        else:
            jerk_norm = 0.0
        self._prev_accel = acc.copy()

        self._accel_hist.append(acc)
        if len(self._accel_hist) > 10:
            self._accel_hist.pop(0)
        if len(self._accel_hist) >= 2:
            mat = np.stack(self._accel_hist, axis=0)
            vib_rms = float(np.sqrt(np.mean(np.var(mat, axis=0))) + 0.3 * np.linalg.norm(ang))
        else:
            vib_rms = float(0.3 * np.linalg.norm(ang))

        gyro_yaw_rate = float(abs(ang[2]))
        cadence_proxy = float(math.hypot(ang[0], ang[1]) * 4.0 + dyn_acc * 0.5)
        tilt_energy = float(math.hypot(ang[0], ang[1]) + 0.08 * math.hypot(acc[0], acc[1]))

        raw_vec = [accel_mag, jerk_norm, gyro_yaw_rate, vib_rms, cadence_proxy, tilt_energy]
        self._imu_ema = self._smooth(self._imu_ema, raw_vec)
        return [float(x) for x in self._imu_ema]

    def extract_proximity(self, scan_msg: Any, dt: Optional[float] = None) -> list[float]:
        """Extract 6D rangefinder features [min_range, closing_vel, spread, ambient, asym, density]."""
        ranges_raw = _get(scan_msg, "ranges", None)
        if ranges_raw is None:
            # Optional sensor_msgs/Range support
            single_r = float(_get(scan_msg, "range", 8.0) or 8.0)
            ranges_arr = np.full(16, single_r, dtype=np.float64)
            rmin_lim = float(_get(scan_msg, "min_range", 0.2) or 0.2)
            rmax_lim = float(_get(scan_msg, "max_range", 15.0) or 15.0)
        else:
            ranges_arr = np.asarray(list(ranges_raw), dtype=np.float64)
            rmin_lim = float(_get(scan_msg, "range_min", 0.2) or 0.2)
            rmax_lim = float(_get(scan_msg, "range_max", 15.0) or 15.0)

        finite = np.isfinite(ranges_arr) & (ranges_arr >= rmin_lim) & (ranges_arr <= rmax_lim)
        if np.any(finite):
            valid = ranges_arr[finite]
            # Clamp cleaned full scan array for sector symmetry
            cleaned = np.where(np.isfinite(ranges_arr), np.clip(ranges_arr, rmin_lim, rmax_lim), rmax_lim)
            n = len(cleaned)
            q0, q1 = n // 3, (2 * n) // 3
            fwd = cleaned[q0:q1] if q1 > q0 else cleaned
            min_range = float(np.percentile(fwd, 10))
            mean_range = float(np.mean(valid))
            radial_spread = float(np.std(valid))
            left_mean = float(np.mean(cleaned[n // 2 :])) if n >= 2 else mean_range
            right_mean = float(np.mean(cleaned[: n // 2])) if n >= 2 else mean_range
            asymmetry = float(abs(left_mean - right_mean) / max(mean_range, 1.0))
            obstacle_density = float(np.mean(valid < 6.0))
        else:
            min_range = rmax_lim
            mean_range = rmax_lim
            radial_spread = 0.05
            asymmetry = 0.05
            obstacle_density = 0.05

        step_dt = max(1e-3, float(dt) if dt is not None else self.nominal_dt)
        if self._prev_min_range is not None:
            closing_vel = float(max(-5.0, min(8.0, (self._prev_min_range - min_range) / step_dt)))
        else:
            closing_vel = 0.0
        self._prev_min_range = min_range

        # Ambient thermal baseline gently modulated by proximity clutter
        ambient_c = float(23.5 + 0.8 * obstacle_density)
        raw_vec = [min_range, closing_vel, radial_spread, ambient_c, asymmetry, obstacle_density]
        self._prox_ema = self._smooth(self._prox_ema, raw_vec)
        return [float(x) for x in self._prox_ema]

    def extract_synthetic_rotor_audio(
        self,
        odom_msg: Any,
        imu_vec: Sequence[float],
        step: int,
    ) -> list[float]:
        """Derive explicitly labeled synthetic 6D rotor-RPM acoustic proxy from odom + IMU."""
        twist = _get(_get(odom_msg, "twist", None), "twist", None) if odom_msg is not None else None
        if twist is None and isinstance(odom_msg, Mapping):
            twist = odom_msg.get("twist")
        lin = _get(twist, "linear", None) if twist is not None else None
        vx = float(_get(lin, "x", 0.0) if lin is not None else 0.0)
        vy = float(_get(lin, "y", 0.0) if lin is not None else 0.0)
        vz = float(_get(lin, "z", 0.0) if lin is not None else 0.0)

        horiz_speed = math.hypot(vx, vy)
        climb_effort = abs(vz)
        imu_dyn = max(0.0, float(imu_vec[0]) - 9.81) + 0.35 * float(imu_vec[3])

        # Physical harmonic rotor proxy scaled near acoustic baseline
        rms_db = 64.0 + 3.2 * min(horiz_speed, 5.0) + 4.5 * min(climb_effort, 2.5) + 0.6 * imu_dyn
        low_band = 0.42 + 0.07 * min(horiz_speed + climb_effort, 4.0)
        mid_rotor = 0.38 + 0.05 * math.sin(step * 0.25) + 0.04 * min(imu_dyn, 2.0)
        high_harmonic = 0.24 + 0.05 * min(horiz_speed, 4.0)
        centroid = 1480.0 + 160.0 * min(horiz_speed, 4.0) + 120.0 * min(climb_effort, 2.0)
        zcr = 0.18 + 0.025 * min(horiz_speed + imu_dyn * 0.3, 4.0)

        noise = self._rng.normal(0.0, 0.015, size=6)
        vec = np.array([rms_db, low_band, mid_rotor, high_harmonic, centroid, zcr], dtype=np.float64) + noise
        vec[0] = max(35.0, min(98.0, vec[0]))
        vec[4] = max(400.0, min(3800.0, vec[4]))
        return [float(x) for x in vec]

    def extract_frame(
        self,
        image_msg: Any,
        imu_msg: Any,
        scan_msg: Any,
        odom_msg: Any,
        step: int,
        dt: Optional[float] = None,
    ) -> ExtractedGazeboFrame:
        vis, blackout = self.extract_vision(image_msg)
        imu = self.extract_imu(imu_msg, dt=dt)
        prox = self.extract_proximity(scan_msg, dt=dt)
        aud = self.extract_synthetic_rotor_audio(odom_msg, imu, step)
        return ExtractedGazeboFrame(
            vision=vis,
            audio=aud,
            vibration_imu=imu,
            proximity_env=prox,
            camera_blackout=blackout,
            audio_source_tag=SYNTHETIC_AUDIO_TAG,
        )


class HoverAnchorCalibrator:
    """20-frame hover calibration anchoring Gazebo streams to dataset_stats.json bounds."""

    def __init__(self, anchor_frames: int = 20, stats_path: Optional[Path] = None) -> None:
        self.anchor_frames = max(5, int(anchor_frames))
        self.target_mean, self.target_std = load_dataset_stats(stats_path)
        self.nominal_center = {
            m: (
                np.asarray(SAFE_CLEAR_NOMINAL[m], dtype=np.float64)
                if m in ("vibration_imu", "proximity_env")
                else self.target_mean[m]
            )
            for m in MODALITIES
        }
        self._buffers: dict[str, list[np.ndarray]] = {m: [] for m in MODALITIES}
        self._fast_mean: dict[str, Optional[np.ndarray]] = {m: None for m in MODALITIES}
        self._out_ema: dict[str, Optional[np.ndarray]] = {m: None for m in MODALITIES}
        self._post_cal_steps: int = 0
        self.gz_mean: Optional[dict[str, np.ndarray]] = None
        self.gz_std: Optional[dict[str, np.ndarray]] = None

        self._min_gz_std: dict[str, np.ndarray] = {
            "vision": np.array([0.35, 0.03, 0.04, 0.05, 0.08, 0.20], dtype=np.float64),
            "audio": np.array([3.5, 0.08, 0.08, 0.08, 180.0, 0.03], dtype=np.float64),
            "vibration_imu": np.array([0.45, 0.55, 0.12, 0.12, 0.35, 0.06], dtype=np.float64),
            "proximity_env": np.array([1.2, 0.65, 0.35, 0.45, 0.06, 0.12], dtype=np.float64),
        }

    @property
    def is_calibrated(self) -> bool:
        return self.gz_mean is not None and self.gz_std is not None

    @property
    def progress(self) -> float:
        if self.is_calibrated:
            return 1.0
        n = min(len(self._buffers[m]) for m in MODALITIES)
        return float(min(1.0, n / float(self.anchor_frames)))

    def observe_and_scale(self, raw: ExtractedGazeboFrame) -> dict[str, list[float]]:
        """Update hover anchor over first N frames and return SenseFusion-scaled 4x6D vectors."""
        raw_vecs = {
            "vision": np.asarray(raw.vision, dtype=np.float64),
            "audio": np.asarray(raw.audio, dtype=np.float64),
            "vibration_imu": np.asarray(raw.vibration_imu, dtype=np.float64),
            "proximity_env": np.asarray(raw.proximity_env, dtype=np.float64),
        }

        if not self.is_calibrated:
            # Skip blackout frames from clean baseline calibration
            if not raw.camera_blackout:
                for m in MODALITIES:
                    vec = np.nan_to_num(raw_vecs[m], nan=0.0, posinf=0.0, neginf=0.0)
                    self._buffers[m].append(vec)
                if all(len(self._buffers[m]) >= self.anchor_frames for m in MODALITIES):
                    self.gz_mean = {}
                    self.gz_std = {}
                    for m in MODALITIES:
                        stack = np.stack(self._buffers[m], axis=0)
                        self.gz_mean[m] = stack.mean(axis=0)
                        self.gz_std[m] = np.maximum(stack.std(axis=0), self._min_gz_std[m])

            # During initial hover anchor, emit zero-DC micro-excitation around target_mean
            # so Sentinel never sees acceleration ramp bias before anchor lock completes
            out: dict[str, list[float]] = {}
            for m in MODALITIES:
                fm = self._fast_mean[m]
                fm = raw_vecs[m].copy() if fm is None else (0.25 * raw_vecs[m] + 0.75 * fm)
                self._fast_mean[m] = fm
                z_init = np.tanh((raw_vecs[m] - fm) / np.maximum(self._min_gz_std[m], 1e-4)) * 0.14
                mapped = self.nominal_center[m] + z_init * self.target_std[m]
                clipped = self._clip_physical(m, mapped)
                prev = self._out_ema[m]
                smoothed = clipped if prev is None else (0.18 * clipped + 0.82 * prev)
                self._out_ema[m] = smoothed
                out[m] = [float(x) for x in smoothed]
            if raw.camera_blackout:
                out["vision"] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            return out

        assert self.gz_mean is not None and self.gz_std is not None
        self._post_cal_steps += 1
        cal_ramp = min(1.0, self._post_cal_steps / 12.0)
        scaled: dict[str, list[float]] = {}
        for m in MODALITIES:
            if m == "vision" and raw.camera_blackout:
                scaled[m] = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
                continue
            # Gently track slow maneuver baseline shifts while preserving local dynamic waves
            self.gz_mean[m] = 0.03 * raw_vecs[m] + 0.97 * self.gz_mean[m]
            z_rel = (raw_vecs[m] - self.gz_mean[m]) / self.gz_std[m]
            z_mapped = np.tanh(z_rel / 4.0) * (0.26 * cal_ramp)
            mapped = self.nominal_center[m] + z_mapped * self.target_std[m]
            clipped = self._clip_physical(m, mapped)
            prev = self._out_ema[m]
            smoothed = clipped if prev is None else (0.18 * clipped + 0.82 * prev)
            self._out_ema[m] = smoothed
            scaled[m] = [float(x) for x in smoothed]
        return scaled

    @staticmethod
    def _clip_physical(mod: str, vec: np.ndarray) -> np.ndarray:
        clipped = vec.copy()
        if mod == "vision":
            clipped[0] = max(0.0, clipped[0])
            clipped[1] = float(np.clip(clipped[1], 0.0, 1.5))
            clipped[2] = float(np.clip(clipped[2], 0.02, 1.2))
            clipped[5] = float(np.clip(clipped[5], 0.0, 6.0))
        elif mod == "audio":
            clipped[0] = float(np.clip(clipped[0], 25.0, 115.0))
            clipped[4] = float(np.clip(clipped[4], 200.0, 5000.0))
        elif mod == "vibration_imu":
            clipped[0] = float(np.clip(clipped[0], 4.0, 24.0))
            clipped[3] = float(np.clip(clipped[3], 0.0, 3.0))
        elif mod == "proximity_env":
            clipped[0] = float(np.clip(clipped[0], 0.2, 20.0))
            clipped[1] = float(np.clip(clipped[1], -5.0, 10.0))
        return clipped
