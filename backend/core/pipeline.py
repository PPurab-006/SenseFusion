"""Unified real-time SenseFusion inference pipeline with TAO Operational Gate."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch

from backend.core.config import (
    ARTIFACTS_DIR,
    FEATURES_PER_MODALITY,
    MODALITIES,
    NUM_CLASSES,
    NUM_MODALITIES,
    SCENE_CLASSES,
    get_artifacts_dir,
    load_domain_metadata,
)
from backend.core.conformal import (
    MondrianConformalCalibrator,
    load_conformal_artifacts,
)
from backend.core.contracts import (
    DECFInferenceResult,
    ModalityName,
    ModalityReconstruction,
    MultiModalFrame,
    OperationalGate,
    RawModalitySample,
    RecalibrationStage,
    SensorStatus,
)
from backend.core.decf_model import DECFNetwork
from backend.core.recalibration import RecalibrationManager
from backend.core.sentinel import SensorHealthSentinel


class SenseFusionPipeline:
    """End-to-end real-time inference pipeline unifying Sentinel, Recalibration, DECF, and Mondrian CP."""

    def __init__(
        self,
        model: DECFNetwork,
        sentinel: SensorHealthSentinel,
        conformal: MondrianConformalCalibrator,
        mean_by_mod: dict[str, np.ndarray],
        std_by_mod: dict[str, np.ndarray],
        recalibration: Optional[RecalibrationManager] = None,
        device: Optional[torch.device] = None,
        class_names: Optional[list[str]] = None,
        domain_name: str = "STREET_HAZARD",
    ) -> None:
        self.device = device or torch.device("cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(1)
        self.model = model.to(self.device)
        self.model.eval()
        self.sentinel = sentinel
        self.conformal = conformal
        self.mean_by_mod = {m: np.asarray(mean_by_mod[m], dtype=np.float64) for m in MODALITIES}
        self.std_by_mod = {m: np.asarray(std_by_mod[m], dtype=np.float64) for m in MODALITIES}
        self.recalibration = recalibration or RecalibrationManager()
        default_classes = [SCENE_CLASSES[i] for i in range(NUM_CLASSES)]
        self.class_names: list[str] = (
            list(class_names) if (class_names and len(class_names) == NUM_CLASSES) else default_classes
        )
        self.domain_name = str(domain_name)

    @classmethod
    def from_artifacts(
        cls,
        artifacts_dir: Optional[Path] = None,
        device: Optional[str] = None,
    ) -> "SenseFusionPipeline":
        """Load trained model, Sentinel calibration, conformal quantiles, and dataset scaler."""
        art_dir = artifacts_dir or get_artifacts_dir()
        domain_name, class_names = load_domain_metadata(art_dir)
        stats = json.loads((art_dir / "dataset_stats.json").read_text(encoding="utf-8"))
        mean_by_mod = {m: np.asarray(stats["mean"][m], dtype=np.float64) for m in MODALITIES}
        std_by_mod = {m: np.asarray(stats["std"][m], dtype=np.float64) for m in MODALITIES}

        sentinel = SensorHealthSentinel.load(art_dir / "sentinel_calibration.json")
        conformal, _ = load_conformal_artifacts(art_dir / "conformal_quantiles.json")

        dev = torch.device(device) if device else torch.device("cpu")
        ckpt = torch.load(art_dir / "decf_model.pt", map_location=dev, weights_only=True)
        cfg = ckpt.get("config", {})
        model = DECFNetwork(**cfg)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()

        return cls(
            model=model,
            sentinel=sentinel,
            conformal=conformal,
            mean_by_mod=mean_by_mod,
            std_by_mod=std_by_mod,
            device=dev,
            class_names=class_names,
            domain_name=domain_name,
        )

    def reset(self) -> None:
        """Reset Sentinel temporal buffers and RecalibrationManager state between episodes."""
        self.sentinel.reset()
        self.recalibration.reset()

    @torch.inference_mode()
    def _run_model_cached(
        self,
        x_np: np.ndarray,
        w_np: np.ndarray,
        cache: dict[bytes, dict[str, Any]],
    ) -> dict[str, Any]:
        # Zero out w==0 rows so cache key is invariant to masked values
        w_clean = np.clip(w_np, 0.0, 1.0).astype(np.float32)
        x_clean = np.where((w_clean > 0.0)[:, None], x_np, 0.0).astype(np.float32)
        key = w_clean.tobytes() + x_clean.tobytes()
        if key in cache:
            return cache[key]
        x_t = torch.from_numpy(x_clean).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        w_t = torch.from_numpy(w_clean).unsqueeze(0).to(device=self.device, dtype=torch.float32)
        out = self.model(x_t, w_t)
        cache[key] = out
        return out

    def _build_sentinel_frame(
        self,
        frame: MultiModalFrame,
        locked_biases: dict[str, Optional[np.ndarray]],
    ) -> MultiModalFrame:
        """Create a Sentinel-safe frame (no oracle, subtracting locked post-recovery bias)."""
        samples_adj: dict[str, RawModalitySample] = {}
        for mod in MODALITIES:
            samp = frame.samples[mod]
            bias = locked_biases.get(mod)
            if (
                bias is not None
                and samp.available
                and samp.values is not None
                and np.all(np.isfinite(samp.values))
            ):
                adj_vals = np.asarray(samp.values, dtype=np.float64) - bias * self.std_by_mod[mod]
                samples_adj[mod] = RawModalitySample(
                    modality=samp.modality,
                    values=[float(v) for v in adj_vals],
                    timestamp_ms=samp.timestamp_ms,
                    available=True,
                )
            else:
                samples_adj[mod] = RawModalitySample(
                    modality=samp.modality,
                    values=list(samp.values) if samp.values is not None else None,
                    timestamp_ms=samp.timestamp_ms,
                    available=samp.available,
                )
        return MultiModalFrame(
            step=frame.step,
            timestamp_ms=frame.timestamp_ms,
            true_label=None,
            true_latent_state=None,
            oracle_clean_features=None,
            samples=samples_adj,
        )

    @torch.inference_mode()
    def process_frame(self, frame: MultiModalFrame) -> DECFInferenceResult:
        """Run full Sentinel -> Recalibration -> DECF -> Mondrian CP -> TAO Gate."""
        t0 = time.perf_counter()

        # 1. Extract raw standardized features (never reading oracle_clean_features)
        raw_std_by_mod: dict[str, Optional[np.ndarray]] = {}
        available_by_mod: dict[str, bool] = {}
        prev_locked: dict[str, bool] = {}
        locked_biases: dict[str, Optional[np.ndarray]] = {}

        for mod in MODALITIES:
            samp = frame.samples[mod]
            prev_locked[mod] = self.recalibration.is_bias_locked(mod)
            locked_biases[mod] = (
                self.recalibration.get_locked_bias(mod) if prev_locked[mod] else None
            )
            if samp.available and samp.values is not None:
                arr = np.asarray(samp.values, dtype=np.float64)
                if np.all(np.isfinite(arr)):
                    raw_std_by_mod[mod] = (arr - self.mean_by_mod[mod]) / self.std_by_mod[mod]
                    available_by_mod[mod] = True
                else:
                    raw_std_by_mod[mod] = None
                    available_by_mod[mod] = False
            else:
                raw_std_by_mod[mod] = None
                available_by_mod[mod] = False

        # 2. Sentinel evaluation (with locked constant post-recovery biases compensated)
        sentinel_frame = self._build_sentinel_frame(frame, locked_biases)
        sentinel_out = self.sentinel.evaluate(sentinel_frame)

        # 3. 3-Stage Recalibration Handshake + LOO Reconstruction (with per-frame cache)
        forward_cache: dict[bytes, dict[str, Any]] = {}

        def _loo_fn(
            target_idx: int,
            base_x: dict[str, np.ndarray],
            base_w: dict[str, float],
        ) -> tuple[np.ndarray, np.ndarray]:
            x_arr = np.stack([base_x[m] for m in MODALITIES], axis=0)
            w_arr = np.array([base_w[m] for m in MODALITIES], dtype=np.float32)
            w_arr[target_idx] = 0.0
            x_arr[target_idx] = 0.0
            out = self._run_model_cached(x_arr, w_arr, forward_cache)
            return (
                out["mu_hat"][0, target_idx].detach().cpu().numpy().astype(np.float64),
                out["sigma_hat"][0, target_idx].detach().cpu().numpy().astype(np.float64),
            )

        recal_outputs = self.recalibration.step(
            raw_std_by_mod=raw_std_by_mod,
            available_by_mod=available_by_mod,
            sentinel_out=sentinel_out,
            loo_reconstruct_fn=_loo_fn,
        )

        # Clear Sentinel EWMA memory on the exact frame a verified BIAS_AUDIT locks in bias
        for mod in MODALITIES:
            if not prev_locked[mod] and self.recalibration.is_bias_locked(mod):
                self.sentinel.clear_modality_fault_memory(mod)

        # 4. Run DECF forward pass with resolved values and effective weights (reusing cache)
        x_in = np.stack([recal_outputs[m].values_std for m in MODALITIES], axis=0)
        w_in = np.array([recal_outputs[m].effective_w for m in MODALITIES], dtype=np.float32)
        decf_out = self._run_model_cached(x_in, w_in, forward_cache)
        probs = decf_out["probs"].squeeze(0).detach().cpu().numpy().astype(np.float64)
        probs = probs / max(float(probs.sum()), 1e-8)
        combined_vacuity = float(decf_out["vacuity"].squeeze(0).item())
        dempster_conflict = float(decf_out["conflict"].squeeze(0).item())
        mod_vacs = decf_out["modality_vacuities"].squeeze(0).detach().cpu().numpy().astype(np.float64)

        # 5. Build reconstruction payloads in both standardized and physical units
        reconstructions: dict[str, ModalityReconstruction] = {}
        eff_weights: dict[str, float] = {}
        statuses: dict[str, SensorStatus] = {}
        detected_faults = {m: sentinel_out.reports[m].detected_fault for m in MODALITIES}
        modality_mask: list[int] = []
        per_modality_vacuity: dict[str, float] = {}

        for idx, mod in enumerate(MODALITIES):
            ro = recal_outputs[mod]
            eff_weights[mod] = float(ro.effective_w)
            statuses[mod] = ro.sensor_status
            modality_mask.append(1 if ro.effective_w >= 0.25 else 0)
            per_modality_vacuity[mod] = float(min(1.0, max(0.0, mod_vacs[idx])))

            raw_phys = self.mean_by_mod[mod] + self.std_by_mod[mod] * ro.values_std
            unc_phys = self.std_by_mod[mod] * ro.uncertainty_std
            reconstructions[mod] = ModalityReconstruction(
                modality=ModalityName(mod),
                origin=ro.origin,
                values=[float(v) for v in ro.values_std],
                raw_values=[float(v) for v in raw_phys],
                uncertainty_std=[float(v) for v in unc_phys],
                reliability=float(ro.effective_w),
                source_modalities=list(ro.source_modalities),
                recalibration_stage=ro.stage,
                recalibration_progress=float(ro.progress),
                estimated_bias_norm=float(ro.estimated_bias_norm),
            )

        # 6. Mondrian Conformal Prediction Set
        cset = self.conformal.predict_set(
            probs=probs,
            vacuity=combined_vacuity,
            mask=modality_mask,
            weights=eff_weights,
            statuses=statuses,
        )
        predicted_class = int(np.argmax(probs))
        predicted_label = self.class_names[predicted_class]
        conformal_labels = [self.class_names[c] for c in cset]
        conformal_set_size = len(cset)

        # 7. Epistemic Integrity (%) and 3-Way Operational Gate (TAO)
        epistemic_integrity = float(min(100.0, max(0.0, 100.0 * sum(eff_weights.values()) / float(NUM_MODALITIES))))
        usable_count = sum(modality_mask)
        any_recalibrating = any(
            recal_outputs[m].stage != RecalibrationStage.NONE for m in MODALITIES
        )

        if conformal_set_size >= 3 or combined_vacuity >= 0.65 or usable_count == 0:
            gate = OperationalGate.SAFE_DEFER
            reasons = []
            if usable_count == 0:
                reasons.append("zero active sensors")
            if conformal_set_size >= 3:
                reasons.append(f"wide conformal set ({conformal_set_size})")
            if combined_vacuity >= 0.65:
                reasons.append(f"high epistemic vacuity ({combined_vacuity:.2f})")
            gate_reason = "Defer to human/safe fallback: " + ", ".join(reasons)
        elif (
            conformal_set_size == 1
            and combined_vacuity < 0.35
            and epistemic_integrity >= 75.0
            and not any_recalibrating
        ):
            gate = OperationalGate.AUTONOMOUS
            gate_reason = (
                f"Singleton conformal set ({predicted_label}), low vacuity "
                f"({combined_vacuity:.2f}), integrity {epistemic_integrity:.1f}%"
            )
        else:
            gate = OperationalGate.INFERRED_ADVISORY
            gate_reason = (
                f"Advisory mode: {usable_count}/4 active streams, set size={conformal_set_size}, "
                f"vacuity={combined_vacuity:.2f}, integrity={epistemic_integrity:.1f}%"
            )

        latency_ms = (time.perf_counter() - t0) * 1000.0

        return DECFInferenceResult(
            step=frame.step,
            timestamp_ms=frame.timestamp_ms,
            modality_mask=modality_mask,
            reliability_weights=eff_weights,
            sensor_statuses=statuses,
            detected_faults=detected_faults,
            reconstructions=reconstructions,
            predicted_class=predicted_class,
            predicted_label=predicted_label,
            class_probabilities=[float(p) for p in probs],
            conformal_prediction_set=cset,
            conformal_labels=conformal_labels,
            conformal_set_size=conformal_set_size,
            combined_vacuity=float(min(1.0, max(0.0, combined_vacuity))),
            dempster_conflict=float(min(1.0, max(0.0, dempster_conflict))),
            per_modality_vacuity=per_modality_vacuity,
            epistemic_integrity=epistemic_integrity,
            operational_gate=gate,
            gate_reason=gate_reason,
            inference_latency_ms=float(latency_ms),
            true_label=frame.true_label,
            oracle_clean_features=(
                {m: list(v) for m, v in frame.oracle_clean_features.items()}
                if frame.oracle_clean_features is not None
                else None
            ),
        )
