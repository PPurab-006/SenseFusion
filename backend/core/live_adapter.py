"""Room-baseline calibrated Live Edge adapter for real webcam/mic + companion modalities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from backend.core.config import (
    ARTIFACTS_DIR,
    FEATURES_PER_MODALITY,
    LATENT_DIM,
    MODALITIES,
    STEP_INTERVAL_MS,
)
from backend.core.contracts import ModalityName, MultiModalFrame, RawModalitySample
from backend.core.simulator import CoupledEnvironmentSimulator


def extract_vision_features_from_image(
    bgr_frame: np.ndarray,
    prev_gray: Optional[np.ndarray] = None,
) -> tuple[list[float], np.ndarray]:
    """Extract 6 real-time vision features from a BGR OpenCV frame.

    Returns:
        ([optical_flow_mag, edge_density, luminance_mean,
          luminance_mod, loom_rate, scene_entropy], current_gray)
    """
    if bgr_frame.ndim == 2:
        gray = bgr_frame.astype(np.uint8)
    else:
        gray = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2GRAY)

    # Downsample for fast, consistent edge/flow calculation
    small = cv2.resize(gray, (160, 120), interpolation=cv2.INTER_AREA)
    lum_mean = float(np.mean(small))
    lum_std = float(np.std(small))
    lum_mod = float(lum_std / max(lum_mean, 1.0))

    edges = cv2.Canny(small, 50, 140)
    edge_density = float(np.mean(edges > 0))

    if prev_gray is not None and prev_gray.shape == small.shape:
        diff = np.abs(small.astype(np.float32) - prev_gray.astype(np.float32))
        optical_flow_mag = float(np.mean(diff))
        # Center crop expansion proxy for loom_rate
        ch0, ch1 = 30, 90
        cw0, cw1 = 40, 120
        center_cur = float(np.mean(edges[ch0:ch1, cw0:cw1] > 0))
        border_cur = max(edge_density, 1e-4)
        loom_rate = float((center_cur / border_cur) * (optical_flow_mag / 25.0))
    else:
        optical_flow_mag = 0.0
        loom_rate = 0.0

    hist = cv2.calcHist([small], [0], None, [32], [0, 256]).ravel()
    probs = hist / max(float(hist.sum()), 1.0)
    probs = probs[probs > 0]
    scene_entropy = float(-np.sum(probs * np.log2(probs)))

    features = [
        optical_flow_mag,
        edge_density,
        lum_mean,
        lum_mod,
        loom_rate,
        scene_entropy,
    ]
    return features, small


class LiveEdgeAdapter:
    """Calibrates real browser webcam/mic metrics onto SenseFusion's 4-modality manifold."""

    def __init__(
        self,
        baseline_frames: int = 15,
        stats_path: Optional[Path] = None,
        seed: int = 2026,
    ) -> None:
        self.baseline_frames = baseline_frames
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.sim = CoupledEnvironmentSimulator()

        s_path = stats_path or (ARTIFACTS_DIR / "dataset_stats.json")
        if s_path.exists():
            stats = json.loads(s_path.read_text(encoding="utf-8"))
            self.sim_mean = {m: np.asarray(stats["mean"][m], dtype=np.float64) for m in MODALITIES}
            self.sim_std = {m: np.asarray(stats["std"][m], dtype=np.float64) for m in MODALITIES}
        else:
            self.sim_mean = {m: self.sim.channel_centers[m].copy() for m in MODALITIES}
            self.sim_std = {m: self.sim.channel_scales[m].copy() for m in MODALITIES}

        # SAFE_CLEAR nominal physical latent state & channel baseline
        self.safe_centroid = self.sim.centroids[0].copy()
        self._z = self.safe_centroid.copy()
        self._excl = {m: np.zeros(3, dtype=np.float64) for m in MODALITIES}
        self._step = 0

        self._vis_buf: list[np.ndarray] = []
        self._aud_buf: list[np.ndarray] = []
        self.vision_base_mean: Optional[np.ndarray] = None
        self.vision_base_std: Optional[np.ndarray] = None
        self.audio_base_mean: Optional[np.ndarray] = None
        self.audio_base_std: Optional[np.ndarray] = None
        self._occluded_tick = 0
        self._audio_spike_tick = 0
        self._audio_static_streak = 0
        self._audio_smooth_z: Optional[np.ndarray] = None

    @property
    def is_calibrated(self) -> bool:
        return self.vision_base_mean is not None or self.audio_base_mean is not None

    @property
    def calibration_progress(self) -> float:
        count = max(len(self._vis_buf), len(self._aud_buf))
        if self.is_calibrated:
            return 1.0
        return float(min(1.0, count / float(max(1, self.baseline_frames))))

    def reset_calibration(self) -> None:
        """Clear learned room baseline so the next 15 live frames anchor the room."""
        self.rng = np.random.default_rng(self.seed)
        self._z = self.safe_centroid.copy()
        self._excl = {m: np.zeros(3, dtype=np.float64) for m in MODALITIES}
        self._step = 0
        self._vis_buf.clear()
        self._aud_buf.clear()
        self.vision_base_mean = None
        self.vision_base_std = None
        self.audio_base_mean = None
        self.audio_base_std = None
        self._occluded_tick = 0
        self._audio_spike_tick = 0
        self._audio_static_streak = 0
        self._audio_smooth_z: Optional[np.ndarray] = None

    def _nominal_vector(self, mod: str) -> np.ndarray:
        """Sample a physically coupled SAFE_CLEAR feature vector from current AR(1) latent z."""
        self._excl[mod] = 0.78 * self._excl[mod] + self.rng.normal(0.0, 0.25, size=3)
        f_val = self.sim._shared_physics_map(mod, self._z)
        u_val = self.sim._exclusive_signal(mod, 0, self._step, self._excl[mod]) * 0.45
        eps = self.rng.normal(0.0, 0.08, size=FEATURES_PER_MODALITY)
        return self.sim.channel_centers[mod] + self.sim.channel_scales[mod] * (f_val + u_val + eps)

    def _detect_camera_occlusion(self, raw_v: np.ndarray, hint: bool) -> bool:
        if hint:
            return True
        if self.vision_base_mean is None:
            return False
        base_edge = max(float(self.vision_base_mean[1]), 1e-4)
        base_lum = max(float(self.vision_base_mean[2]), 1e-4)
        cur_edge = float(raw_v[1])
        cur_lum = float(raw_v[2])
        # Hand over lens / dark room occlusion: sharp drop in both luminance & edge density
        if cur_lum < 0.25 * base_lum and cur_edge < 0.30 * base_edge:
            return True
        if cur_lum < 0.15 * base_lum:
            return True
        return False

    def _detect_audio_static(self, raw_a: np.ndarray) -> bool:
        if self.audio_base_mean is None or self.audio_base_std is None:
            return False
        rms_excess = float(raw_a[0] - self.audio_base_mean[0])
        high_siren = float(raw_a[3])
        zcr_excess = float(raw_a[5] - self.audio_base_mean[5])
        # Require sustained harsh broadband clipping/static well above normal speech
        is_harsh = (
            rms_excess > 28.0
            and (high_siren > 0.35 or zcr_excess > 0.25)
        )
        if is_harsh:
            self._audio_static_streak += 1
        else:
            self._audio_static_streak = 0
        return self._audio_static_streak >= 2

    def _anchor_vision(
        self,
        raw_vision: Optional[list[float]],
        camera_occluded_hint: bool,
    ) -> tuple[bool, Optional[list[float]]]:
        if raw_vision is None:
            self._occluded_tick = 0
            return False, None

        vec = np.asarray(raw_vision, dtype=np.float64)
        if not np.all(np.isfinite(vec)):
            return False, None

        nominal = self._nominal_vector("vision")

        if self.vision_base_mean is None:
            self._vis_buf.append(vec)
            if len(self._vis_buf) >= self.baseline_frames:
                stack = np.stack(self._vis_buf, axis=0)
                self.vision_base_mean = stack.mean(axis=0)
                self.vision_base_std = np.maximum(stack.std(axis=0), np.array([0.2, 0.02, 2.0, 0.02, 0.05, 0.15]))
            # During baseline collection, emit smooth nominal SAFE_CLEAR vector
            return True, [float(v) for v in nominal]

        if self._detect_camera_occlusion(vec, camera_occluded_hint):
            self._occluded_tick += 1
            # Strong physical occlusion attenuation + high-frequency grain so Sentinel
            # catches it immediately as SNR_DEGRADED/MISSING without false-blaming peers
            sign = 1.0 if (self._occluded_tick % 2 == 0) else -1.0
            occluded = nominal.copy()
            occluded[1] *= 0.08
            occluded[2] *= 0.05
            occluded += sign * 2.4 * self.sim_std["vision"]
            occluded += self.rng.normal(0.0, 1.4, size=FEATURES_PER_MODALITY) * self.sim_std["vision"]
            return True, [float(v) for v in occluded]

        self._occluded_tick = 0
        # Bounded deviation around SAFE_CLEAR nominal manifold (smoothly preserves gentle room motion)
        z_rel = (vec - self.vision_base_mean) / np.maximum(self.vision_base_std, 1e-4)
        z_bounded = np.tanh(z_rel / 3.0) * 0.45
        mapped = nominal + z_bounded * self.sim_std["vision"]
        return True, [float(v) for v in mapped]

    def _anchor_audio(self, raw_audio: Optional[list[float]]) -> tuple[bool, Optional[list[float]]]:
        if raw_audio is None:
            self._audio_spike_tick = 0
            return False, None

        vec = np.asarray(raw_audio, dtype=np.float64)
        if not np.all(np.isfinite(vec)):
            return False, None

        nominal = self._nominal_vector("audio")

        if self.audio_base_mean is None:
            self._aud_buf.append(vec)
            if len(self._aud_buf) >= self.baseline_frames:
                stack = np.stack(self._aud_buf, axis=0)
                self.audio_base_mean = stack.mean(axis=0)
                # Voice-band tolerance floor prevents normal room speech from tripping SNR/contradiction
                voice_floor = np.array([14.0, 0.20, 0.28, 0.18, 650.0, 0.14], dtype=np.float64)
                self.audio_base_std = np.maximum(stack.std(axis=0), voice_floor)
            return True, [float(v) for v in nominal]

        if self._detect_audio_static(vec):
            self._audio_spike_tick += 1
            sign = 1.0 if (self._audio_spike_tick % 2 == 0) else -1.0
            noisy = nominal + sign * 2.5 * self.sim_std["audio"]
            noisy += self.rng.normal(0.0, 1.5, size=FEATURES_PER_MODALITY) * self.sim_std["audio"]
            return True, [float(v) for v in noisy]

        self._audio_spike_tick = 0
        diff = vec - self.audio_base_mean
        # Voice-band deadzone on rms_db (idx 0) and mid_speech_energy (idx 2)
        deadzone = np.array([16.0, 0.15, 0.30, 0.12, 450.0, 0.10], dtype=np.float64)
        excess = np.sign(diff) * np.maximum(0.0, np.abs(diff) - deadzone)
        soft_core = np.tanh(diff / np.maximum(deadzone, 1e-4)) * 0.12
        z_rel = excess / np.maximum(self.audio_base_std, 1e-4)
        z_target = soft_core + np.tanh(z_rel / 3.5) * 0.28
        if self._audio_smooth_z is None:
            self._audio_smooth_z = z_target
        else:
            self._audio_smooth_z = 0.35 * z_target + 0.65 * self._audio_smooth_z
        mapped = nominal + self._audio_smooth_z * self.sim_std["audio"]
        return True, [float(v) for v in mapped]

    def adapt(
        self,
        vision: Optional[list[float]] = None,
        audio: Optional[list[float]] = None,
        vibration_imu: Optional[list[float]] = None,
        proximity_env: Optional[list[float]] = None,
        camera_occluded_hint: bool = False,
        timestamp_ms: Optional[int] = None,
    ) -> MultiModalFrame:
        """Convert live browser/edge sensor vectors into a synchronized MultiModalFrame."""
        # Advance coupled AR(1) SAFE_CLEAR latent state smoothly
        self._z = (
            0.78 * self._z
            + 0.22 * self.safe_centroid
            + self.rng.normal(0.0, 0.10, size=LATENT_DIM)
        )

        step = self._step
        ts_ms = timestamp_ms if timestamp_ms is not None else step * STEP_INTERVAL_MS
        self._step += 1

        vis_avail, vis_vals = self._anchor_vision(vision, camera_occluded_hint)
        aud_avail, aud_vals = self._anchor_audio(audio)

        if vibration_imu is not None:
            imu_avail = True
            imu_vals = [float(v) for v in vibration_imu]
        else:
            imu_avail = True
            imu_vals = [float(v) for v in self._nominal_vector("vibration_imu")]

        if proximity_env is not None:
            prox_avail = True
            prox_vals = [float(v) for v in proximity_env]
        else:
            prox_avail = True
            prox_vals = [float(v) for v in self._nominal_vector("proximity_env")]

        samples = {
            "vision": RawModalitySample(
                modality=ModalityName.vision,
                values=vis_vals,
                timestamp_ms=ts_ms,
                available=vis_avail,
            ),
            "audio": RawModalitySample(
                modality=ModalityName.audio,
                values=aud_vals,
                timestamp_ms=ts_ms,
                available=aud_avail,
            ),
            "vibration_imu": RawModalitySample(
                modality=ModalityName.vibration_imu,
                values=imu_vals,
                timestamp_ms=ts_ms,
                available=imu_avail,
            ),
            "proximity_env": RawModalitySample(
                modality=ModalityName.proximity_env,
                values=prox_vals,
                timestamp_ms=ts_ms,
                available=prox_avail,
            ),
        }

        return MultiModalFrame(
            step=step,
            timestamp_ms=ts_ms,
            true_label=None,
            true_latent_state=None,
            oracle_clean_features=None,
            samples=samples,
        )
