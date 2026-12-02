"""End-to-end Batch 1 Gate 1 verification suite."""

from __future__ import annotations

import ast
import sys
import time
import warnings
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import ARTIFACTS_DIR, MODALITIES, NUM_CLASSES  # noqa: E402
from backend.core.contracts import (  # noqa: E402
    FaultSpec,
    FaultType,
    ModalityName,
    MultiModalFrame,
    SensorStatus,
)
from backend.core.fault_injector import ChaosFaultInjector  # noqa: E402
from backend.core.sentinel import SensorHealthSentinel  # noqa: E402
from backend.core.simulator import CoupledEnvironmentSimulator  # noqa: E402


def _check_sentinel_never_references_oracle() -> bool:
    sentinel_src = (PROJECT_ROOT / "backend" / "core" / "sentinel.py").read_text(encoding="utf-8")
    tree = ast.parse(sentinel_src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "oracle_clean_features":
            return False
    return True


def main() -> int:
    results: list[tuple[str, str, bool]] = []

    # 1. Schema & Contract Integrity + Oracle Isolation
    sim = CoupledEnvironmentSimulator()
    sample_frames = list(sim.stream_episode(length=10, seed=7))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        for fr in sample_frames[:3]:
            MultiModalFrame.model_validate_json(fr.model_dump_json())
    oracle_isolated = _check_sentinel_never_references_oracle()
    results.append(
        (
            "Contract JSON Roundtrip & Oracle Isolation",
            f"warnings={len(caught)}, oracle_isolated={oracle_isolated}",
            len(caught) == 0 and oracle_isolated,
        )
    )

    # 2. Physics, Class Balance, Cross-Modal R2, Exchangeability
    splits = sim.generate_dataset_splits(
        n_train=4000,
        n_val=800,
        n_cal=1500,
        n_test=1500,
        seq_len=1,
        save_stats=True,
    )

    balance_ok = True
    balance_parts: list[str] = []
    for sp_name in ("train", "val", "cal", "test"):
        y = splits[sp_name]["y"]
        probs = np.bincount(y, minlength=NUM_CLASSES) / len(y)
        ok = bool(probs.min() >= 0.15 and probs.max() <= 0.25)
        balance_ok = balance_ok and ok
        balance_parts.append(f"{sp_name}:[{probs.min():.2f},{probs.max():.2f}]")
    results.append(("Class Balance (15%-25%)", " ".join(balance_parts), balance_ok))

    hash_ok = (
        splits["train"]["physics_hash"]
        == splits["cal"]["physics_hash"]
        == splits["test"]["physics_hash"]
    )
    results.append(
        ("Physics Exchangeability Hash", f"sha256={sim.physics_hash[:12]}...", hash_ok)
    )

    r2_ok = True
    for mod in MODALITIES:
        others = [m for m in MODALITIES if m != mod]
        X_tr = np.hstack([splits["train"]["X_by_modality"][m] for m in others])
        Y_tr = splits["train"]["X_by_modality"][mod]
        X_te = np.hstack([splits["test"]["X_by_modality"][m] for m in others])
        Y_te = splits["test"]["X_by_modality"][mod]
        reg = Ridge(alpha=1.0).fit(X_tr, Y_tr)
        r2 = float(r2_score(Y_te, reg.predict(X_te)))
        mod_ok = 0.65 < r2 < 0.98
        r2_ok = r2_ok and mod_ok
        results.append((f"Cross-Modal R^2 ({mod})", f"R2={r2:.4f} (target 0.65-0.98)", mod_ok))

    # Calibrate & Save Sentinel
    clean_eps = [
        {
            m: np.array([f.samples[m].values for f in sim.stream_episode(length=200, seed=5000 + s)])
            for m in MODALITIES
        }
        for s in range(5)
    ]
    cal_path = ARTIFACTS_DIR / "sentinel_calibration.json"
    sentinel = SensorHealthSentinel().fit(
        splits["train"]["X_raw_by_modality"],
        episode_sequences=clean_eps,
        save_path=cal_path,
    )
    sentinel = SensorHealthSentinel.load(cal_path)

    # 3. 5-Mode Fault Detection Latency Gate
    fault_specs = [
        (FaultType.HARD_DROPOUT, 1.0, ModalityName.vision, 1),
        (FaultType.FROZEN_STALE, 1.0, ModalityName.vision, 4),
        (FaultType.SNR_DEGRADED, 0.8, ModalityName.audio, 3),
        (FaultType.CONTRADICTION_SPIKE, 0.9, ModalityName.vibration_imu, 2),
        (FaultType.BIAS_DRIFT, 0.8, ModalityName.proximity_env, 12),
    ]
    for ftype, sev, mod, max_lat in fault_specs:
        sentinel.reset()
        inj = ChaosFaultInjector(
            [FaultSpec(modality=mod, fault_type=ftype, severity=sev, start_step=100, end_step=160)]
        )
        det_lat = None
        zero_w_on_drop = True
        no_cross_blame = True
        for f in inj.inject_stream(sim.stream_episode(length=300, seed=101)):
            out = sentinel.evaluate(f)
            if 100 <= f.step <= 160:
                rep = out.reports[mod.value]
                if ftype == FaultType.HARD_DROPOUT and rep.reliability != 0.0:
                    zero_w_on_drop = False
                if det_lat is None and rep.detected_fault == ftype:
                    det_lat = f.step - 100
                if ftype == FaultType.CONTRADICTION_SPIKE:
                    for om in MODALITIES:
                        if om != mod.value and out.reports[om].status != SensorStatus.OBSERVED:
                            no_cross_blame = False
        passed = (
            det_lat is not None
            and det_lat <= max_lat
            and zero_w_on_drop
            and no_cross_blame
        )
        results.append(
            (
                f"Fault Latency ({ftype.value})",
                f"latency={det_lat} frames (cap <= {max_lat})",
                passed,
            )
        )

    # 4. DUAL-Health False-Positive Gate + Latency Gate
    sentinel.reset()
    frames_500 = list(sim.stream_episode(length=500, seed=202, scenario_name="sharp_switches"))
    switches = sum(
        1 for i in range(1, len(frames_500)) if frames_500[i].true_label != frames_500[i - 1].true_label
    )
    fps = 0
    lat_ms: list[float] = []
    for f in frames_500:
        t0 = time.perf_counter()
        out = sentinel.evaluate(f)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        for m in MODALITIES:
            if out.reports[m].status != SensorStatus.OBSERVED or out.reports[m].detected_fault != FaultType.NONE:
                fps += 1
    fp_pct = 100.0 * fps / (len(frames_500) * len(MODALITIES))
    p95_ms = float(np.percentile(lat_ms, 95))
    results.append(
        (
            "DUAL-Health Regime Switch FP Rate",
            f"FP={fp_pct:.2f}% over {switches} sharp switches (< 2.0%)",
            switches >= 15 and fp_pct < 2.0,
        )
    )
    results.append(
        (
            "Sentinel CPU Latency (p95)",
            f"p95={p95_ms:.3f} ms/frame (< 5.0 ms)",
            p95_ms < 5.0,
        )
    )

    # 5. Multi-Fault Isolation Gate
    sentinel.reset()
    inj_multi = ChaosFaultInjector(
        [
            FaultSpec(
                modality=ModalityName.vision,
                fault_type=FaultType.HARD_DROPOUT,
                severity=1.0,
                start_step=60,
                end_step=200,
            ),
            FaultSpec(
                modality=ModalityName.audio,
                fault_type=FaultType.SNR_DEGRADED,
                severity=0.85,
                start_step=80,
                end_step=180,
            ),
        ]
    )
    min_imu_w, min_prox_w = 1.0, 1.0
    all_vision_missing = True
    audio_flagged = 0
    for f in inj_multi.inject_stream(sim.stream_episode(length=220, seed=303)):
        out = sentinel.evaluate(f)
        if 80 <= f.step <= 180:
            if out.reports["vision"].status != SensorStatus.MISSING:
                all_vision_missing = False
            if out.reports["audio"].status in (SensorStatus.DEGRADED, SensorStatus.MISSING):
                audio_flagged += 1
            min_imu_w = min(min_imu_w, out.reports["vibration_imu"].reliability)
            min_prox_w = min(min_prox_w, out.reports["proximity_env"].reliability)
    multi_ok = (
        all_vision_missing
        and audio_flagged == 101
        and min_imu_w >= 0.80
        and min_prox_w >= 0.80
    )
    results.append(
        (
            "Multi-Fault Isolation Gate",
            f"min_imu_w={min_imu_w:.3f}, min_prox_w={min_prox_w:.3f}, audio_flagged={audio_flagged}/101",
            multi_ok,
        )
    )

    # Print summary table
    print("\n" + "=" * 96)
    print(f"{'Gate 1 Check':<42} | {'Measured Result':<42} | {'Status'}")
    print("-" * 96)
    all_passed = True
    for name, detail, ok in results:
        status_str = "PASS" if ok else "FAIL"
        all_passed = all_passed and ok
        print(f"{name:<42} | {detail:<42} | {status_str}")
    print("=" * 96)
    print(f"Batch 1 Gate Overall: {'ALL PASSED' if all_passed else 'FAILED'}\n")

    return 0 if all_passed else 1


if __name__ == "__main__":
    sys.exit(main())
