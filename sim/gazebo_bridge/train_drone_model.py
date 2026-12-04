"""Train & evaluate Gazebo-domain DECF + ModDrop MLP + Naive + Mondrian CP checkpoint.

Strictly uses episode-level splits from sim/gazebo_bridge/data/gazebo_episodes.npz:
  - Train episodes (0..17): compute dataset_stats.json, Sentinel fit, & PyTorch weights
  - Cal episodes (18..23): calibrate 15-subset Mondrian & Marginal Split-CP quantiles
  - Held-out Test episodes (24..29): final evaluation & drone_eval_report.md

Saves ALL outputs strictly inside sim/gazebo_bridge/artifacts_drone/ (never touching artifacts/).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import (  # noqa: E402
    MODALITIES,
    MODALITY_FEATURES,
    NUM_CLASSES,
    PHYSICS_SEED,
)
from backend.core.conformal import (  # noqa: E402
    MarginalSplitConformalBaseline,
    MondrianConformalCalibrator,
    save_conformal_artifacts,
)
from backend.core.contracts import (  # noqa: E402
    FaultSpec,
    FaultType,
    ModalityName,
    MultiModalFrame,
    RawModalitySample,
)
from backend.core.pipeline import SenseFusionPipeline  # noqa: E402
from backend.core.sentinel import SensorHealthSentinel  # noqa: E402
from backend.core.train import (  # noqa: E402
    _set_deterministic,
    evaluate_ablation,
    train_decf_model,
    train_moddrop_mlp,
    train_naive_early_fusion,
)
from sim.gazebo_bridge.features import SYNTHETIC_AUDIO_TAG  # noqa: E402
from sim.gazebo_bridge.pilot import DRONE_CLASS_NAMES  # noqa: E402

DEFAULT_DATA_PATH = Path(__file__).resolve().parent / "data" / "gazebo_episodes.npz"
DEFAULT_ART_DIR = Path(__file__).resolve().parent / "artifacts_drone"


def _stack_standardized(
    raw_by_mod: dict[str, np.ndarray],
    mean_by_mod: dict[str, np.ndarray],
    std_by_mod: dict[str, np.ndarray],
    idx: np.ndarray,
) -> np.ndarray:
    mats = [((raw_by_mod[m][idx] - mean_by_mod[m]) / std_by_mod[m]) for m in MODALITIES]
    return np.stack(mats, axis=1).astype(np.float32)


def _balance_indices(y: np.ndarray, seed: int = PHYSICS_SEED) -> np.ndarray:
    """Oversample minority classes inside training-only fold so all 5 hazard modes train cleanly."""
    rng = np.random.default_rng(seed)
    cls_idxs = [np.where(y == c)[0] for c in range(NUM_CLASSES)]
    target_n = max(len(c_idx) for c_idx in cls_idxs)
    picked: list[np.ndarray] = []
    for c_idx in cls_idxs:
        if len(c_idx) == target_n:
            picked.append(c_idx)
        else:
            extra = rng.choice(c_idx, size=target_n - len(c_idx), replace=True)
            picked.append(np.concatenate([c_idx, extra]))
    merged = np.concatenate(picked)
    rng.shuffle(merged)
    return merged


def _build_episode_frames(
    raw_by_mod: dict[str, np.ndarray],
    y: np.ndarray,
    ep_ids: np.ndarray,
    target_ep: int,
) -> list[MultiModalFrame]:
    idx = np.where(ep_ids == target_ep)[0]
    frames: list[MultiModalFrame] = []
    for step_i, row_i in enumerate(idx):
        samples = {}
        oracle = {}
        for m in MODALITIES:
            vec = [float(v) for v in raw_by_mod[m][row_i]]
            oracle[m] = vec
            samples[m] = RawModalitySample(
                modality=ModalityName(m),
                timestamp_ms=step_i * 100,
                available=True,
                values=vec,
            )
        frames.append(
            MultiModalFrame(
                step=step_i,
                timestamp_ms=step_i * 100,
                true_label=int(y[row_i]),
                oracle_clean_features=oracle,
                samples=samples,
            )
        )
    return frames


def _evaluate_drone_recalibration_and_latency(
    pipeline: SenseFusionPipeline,
    raw_by_mod: dict[str, np.ndarray],
    y: np.ndarray,
    ep_ids: np.ndarray,
    test_eps: list[int],
) -> tuple[dict[str, Any], dict[str, float]]:
    from backend.core.fault_injector import ChaosFaultInjector

    target_ep = test_eps[0]
    base_frames = _build_episode_frames(raw_by_mod, y, ep_ids, target_ep)

    # Latency benchmark across uncorrupted + occluded held-out episode frames
    pipeline.reset()
    latencies: list[float] = []
    for idx, f in enumerate(base_frames):
        res = pipeline.process_frame(f)
        if idx >= 5:
            latencies.append(res.inference_latency_ms)

    latency_bench = {
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        "mean_latency_ms": round(float(np.mean(latencies)), 3),
    }

    # Recalibration handshake benchmark on held-out episode (steps 30..69 vision dropout, recover +1.5σ bias)
    pipeline.reset()
    start_s = min(30, max(5, len(base_frames) // 4))
    end_s = min(start_s + 30, len(base_frames) - 35)
    inj = ChaosFaultInjector(
        [
            FaultSpec(
                modality=ModalityName.vision,
                fault_type=FaultType.HARD_DROPOUT,
                severity=1.0,
                start_step=start_s,
                end_step=end_s,
                post_recovery_bias=1.5,
            )
        ]
    )
    corrupted = list(inj.inject_stream(base_frames))
    vis_mean = pipeline.mean_by_mod["vision"]
    vis_std = pipeline.std_by_mod["vision"]
    observed_stages: list[str] = []
    naive_series: list[np.ndarray] = []
    decf_series: list[np.ndarray] = []
    oracle_series: list[np.ndarray] = []

    for f in corrupted:
        res = pipeline.process_frame(f)
        rec = res.reconstructions["vision"]
        st_name = rec.recalibration_stage.value
        if not observed_stages or observed_stages[-1] != st_name:
            observed_stages.append(st_name)
        oracle_norm = (np.asarray(f.oracle_clean_features["vision"]) - vis_mean) / vis_std
        oracle_series.append(oracle_norm)
        if f.samples["vision"].available and f.samples["vision"].values is not None:
            naive_norm = (np.asarray(f.samples["vision"].values) - vis_mean) / vis_std
        else:
            naive_norm = np.zeros(6, dtype=np.float64)
        naive_series.append(naive_norm)
        decf_series.append(np.asarray(rec.values, dtype=np.float64))

    naive_arr = np.stack(naive_series, axis=0)
    decf_arr = np.stack(decf_series, axis=0)
    oracle_arr = np.stack(oracle_series, axis=0)

    post_idx = min(end_s + 15, len(base_frames) - 5)
    naive_post = float(np.sqrt(np.mean((naive_arr[post_idx:] - oracle_arr[post_idx:]) ** 2)))
    decf_post = float(np.sqrt(np.mean((decf_arr[post_idx:] - oracle_arr[post_idx:]) ** 2)))
    bias_red = 100.0 * (naive_post - decf_post) / max(naive_post, 1e-8)

    j_lo = max(0, end_s)
    j_hi = min(len(base_frames), end_s + 22)
    naive_jumps = np.linalg.norm(naive_arr[j_lo + 1 : j_hi] - naive_arr[j_lo : j_hi - 1], axis=1)
    decf_jumps = np.linalg.norm(decf_arr[j_lo + 1 : j_hi] - decf_arr[j_lo : j_hi - 1], axis=1)
    naive_max_jump = float(np.max(naive_jumps)) if len(naive_jumps) else 0.0
    decf_max_jump = float(np.max(decf_jumps)) if len(decf_jumps) else 0.0
    jump_reduction_pct = 100.0 * (naive_max_jump - decf_max_jump) / max(naive_max_jump, 1e-8)

    recal_bench = {
        "stage_sequence": observed_stages,
        "naive_post_recovery_rmse": round(naive_post, 4),
        "decf_post_recovery_rmse": round(decf_post, 4),
        "post_recovery_bias_reduction_pct": round(bias_red, 2),
        "naive_max_reentry_jump": round(naive_max_jump, 4),
        "decf_max_reentry_jump": round(decf_max_jump, 4),
        "step_jump_reduction_pct": round(jump_reduction_pct, 2),
    }
    return recal_bench, latency_bench


def _write_eval_report(
    out_path: Path,
    results: dict[str, Any],
    split_counts: dict[str, dict[str, int]],
    total_frames: int,
) -> None:
    s = results["ablation"]["summary"]
    r = results["ablation"]["reconstruction"]
    lat = results["latency"]
    rec = results["recalibration"]
    lines = [
        "# SenseFusion — Gazebo Jetty (`DRONE_GAZEBO`) Held-Out Evaluation Report",
        "",
        f"- **Domain:** `DRONE_GAZEBO` (`{total_frames}` total Gazebo physics frames @ `10 Hz`)",
        f"- **Audio Channel:** `{SYNTHETIC_AUDIO_TAG}` (odom + IMU derived proxy)",
        "- **Strict Episode Split (Zero Leakage):** Train episodes `0–17`, Calibration episodes `18–23`, Held-Out Test episodes `24–29`",
        "",
        "## 1. Episode Split & Class Distribution",
        "",
        "| Split | Episodes | Total | " + " | ".join(DRONE_CLASS_NAMES) + " |",
        "|---|---|---:|" + "|".join(["---:"] * len(DRONE_CLASS_NAMES)) + "|",
    ]
    ep_ranges = {"train": "0–17", "cal": "18–23", "test": "24–29"}
    for sp in ("train", "cal", "test"):
        row = split_counts[sp]
        tot = sum(row.values())
        lines.append(
            f"| `{sp}` | {ep_ranges[sp]} | {tot} | "
            + " | ".join(str(row[c]) for c in DRONE_CLASS_NAMES)
            + " |"
        )

    lines.extend(
        [
            "",
            "## 2. Held-Out Test Episode Benchmark (`DECF` vs `ModDrop MLP` vs `Naive`)",
            "",
            "| Model / Method | Full 4-Sensor Acc | Mean 14-Partial Acc | Mean 15-Subset Cov | Worst-Subset Cov | Coverage Gap (Full vs Partial) |",
            "|---|---:|---:|---:|---:|---:|",
            f"| **DECF + Mondrian CP (Ours)** | **{s['decf_full_accuracy'] * 100:.2f}%** | **{s['decf_mean_partial_accuracy'] * 100:.2f}%** | **{s['marginal_15subset_coverage'] * 100:.2f}%** | **{s['min_subset_coverage'] * 100:.2f}%** | **{s['decf_full_vs_partial_gap'] * 100:.2f} pp** |",
            f"| ModDrop MLP (Matched Params + CE) | {s['moddrop_mlp_full_accuracy'] * 100:.2f}% | {s['moddrop_mlp_partial_accuracy'] * 100:.2f}% | — | — | — |",
            f"| Naive Early Fusion (Zero-Impute) | {s['naive_full_accuracy'] * 100:.2f}% | {s['naive_mean_partial_accuracy'] * 100:.2f}% | — | — | — |",
            f"| Marginal Split-CP Baseline | — | — | {s['marginal_cp_full_coverage'] * 100:.2f}% (full) | {s['marginal_cp_partial_coverage'] * 100:.2f}% (partial avg) | {s['marginal_cp_full_vs_partial_gap'] * 100:.2f} pp |",
            "",
            "## 3. Cross-Modal Reconstruction & Runtime Diagnostics (Held-Out Test)",
            "",
            f"- **Overall LOO Reconstruction RMSE Reduction (vs Zero-Impute):** `{r['overall_rmse_reduction_pct']:.2f}%` (`DECF RMSE = {r['mean_decf_rmse']:.4f}` vs `Zero = {r['mean_zero_impute_rmse']:.4f}`)",
            f"- **90% Conformal/Gaussian Prediction Interval Empirical Coverage:** `{r['overall_interval_90_coverage'] * 100:.2f}%` (`r(|err|, sigma) = {r['overall_error_sigma_pearson_r']:.4f}`)",
            f"- **1-Sensor ModDrop MLP Overconfidence:** `{s['moddrop_mlp_1sensor_mean_confidence'] * 100:.1f}%` mean confidence vs `{s['moddrop_mlp_1sensor_accuracy'] * 100:.1f}%` accuracy (`+{s['moddrop_mlp_overconfidence_on_missing'] * 100:.1f} pp` overconfident)",
            f"- **Missing-Modality Vacuity Exactness ($u^{{(m)}}=1.0$):** max error `{s['missing_modality_vacuity_max_error']:.6f}`",
            f"- **3-Stage Recalibration Handshake (Held-Out Test Ep):** `{' -> '.join(rec['stage_sequence'])}` (post-recovery bias RMSE reduction: `{rec['post_recovery_bias_reduction_pct']:.2f}%`, step jump cut: `{rec['step_jump_reduction_pct']:.2f}%`)",
            f"- **CPU Pipeline Latency:** p50 `{lat['p50_latency_ms']:.3f} ms` · p95 `{lat['p95_latency_ms']:.3f} ms` · mean `{lat['mean_latency_ms']:.3f} ms`",
            "",
            "### Per-Modality LOO Reconstruction",
            "",
            "| Modality | DECF RMSE | Zero-Impute RMSE | RMSE Reduction | 90% Interval Cov |",
            "|---|---:|---:|---:|---:|",
        ]
    )
    for mod in MODALITIES:
        rm = r["per_modality"][mod]
        lines.append(
            f"| `{mod}` | {rm['decf_rmse']:.4f} | {rm['zero_impute_rmse']:.4f} | {rm['rmse_reduction_pct']:.2f}% | {rm['interval_90_coverage'] * 100:.2f}% |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def train_and_evaluate(
    data_path: Path = DEFAULT_DATA_PATH,
    art_dir: Path = DEFAULT_ART_DIR,
    epochs: int = 55,
) -> dict[str, Any]:
    _set_deterministic(PHYSICS_SEED)
    art_dir.mkdir(parents=True, exist_ok=True)

    npz = np.load(data_path, allow_pickle=False)
    raw_by_mod = {m: np.asarray(npz[m], dtype=np.float64) for m in MODALITIES}
    y = np.asarray(npz["y"], dtype=np.int64)
    ep_ids = np.asarray(npz["episode_id"], dtype=np.int64)
    splits = np.asarray(npz["split"])

    train_mask = splits == "train"
    cal_mask = splits == "cal"
    test_mask = splits == "test"

    train_eps = sorted(set(int(e) for e in ep_ids[train_mask]))
    cal_eps = sorted(set(int(e) for e in ep_ids[cal_mask]))
    test_eps = sorted(set(int(e) for e in ep_ids[test_mask]))

    assert set(train_eps).isdisjoint(cal_eps)
    assert set(train_eps).isdisjoint(test_eps)
    assert set(cal_eps).isdisjoint(test_eps)

    split_counts: dict[str, dict[str, int]] = {}
    for sp_name, m_sp in (("train", train_mask), ("cal", cal_mask), ("test", test_mask)):
        split_counts[sp_name] = {
            DRONE_CLASS_NAMES[c]: int(np.sum(y[m_sp] == c)) for c in range(NUM_CLASSES)
        }
        for c in range(NUM_CLASSES):
            assert split_counts[sp_name][DRONE_CLASS_NAMES[c]] > 0, (
                f"Class {DRONE_CLASS_NAMES[c]} missing in {sp_name}"
            )

    # 1. Compute dataset_stats.json STRICTLY on train episodes (0..17)
    train_idx = np.where(train_mask)[0]
    mean_by_mod = {m: raw_by_mod[m][train_idx].mean(axis=0) for m in MODALITIES}
    std_by_mod = {m: np.maximum(raw_by_mod[m][train_idx].std(axis=0), 1e-4) for m in MODALITIES}
    stats_payload = {
        "domain": "DRONE_GAZEBO",
        "num_train_episodes": len(train_eps),
        "num_train_frames": int(len(train_idx)),
        "mean": {m: mean_by_mod[m].tolist() for m in MODALITIES},
        "std": {m: std_by_mod[m].tolist() for m in MODALITIES},
        "feature_names": MODALITY_FEATURES,
    }
    (art_dir / "dataset_stats.json").write_text(json.dumps(stats_payload, indent=2), encoding="utf-8")

    # 2. Save domain_metadata.json
    domain_meta = {
        "domain": "DRONE_GAZEBO",
        "class_names": DRONE_CLASS_NAMES,
        "audio_source_tag": SYNTHETIC_AUDIO_TAG,
        "episode_splits": {"train": train_eps, "cal": cal_eps, "test": test_eps},
        "modality_origins": {
            "vision": "GAZEBO CAMERA",
            "audio": "SYNTHETIC ROTOR PROXY",
            "vibration_imu": "GAZEBO IMU",
            "proximity_env": "GAZEBO LIDAR",
        },
    }
    (art_dir / "domain_metadata.json").write_text(json.dumps(domain_meta, indent=2), encoding="utf-8")

    # 3. Fit SensorHealthSentinel on all train episode sequences cleanly, then adapt temporal envelopes
    # to Gazebo 10 Hz heavy-tailed maneuver transitions (archways/pillars) to avoid false alarms
    train_raw = {m: raw_by_mod[m][train_idx] for m in MODALITIES}
    train_ep_seqs = [
        {m: raw_by_mod[m][ep_ids == eid] for m in MODALITIES}
        for eid in train_eps
    ]
    sentinel = SensorHealthSentinel().fit(train_raw, episode_sequences=train_ep_seqs)

    # Trim first 2 warmup frames per episode when calibrating real slalom d1/d2/ewma bounds
    for mod in MODALITIES:
        d1_list, d2_list, ewma_list = [], [], []
        full_key = sentinel._subset_key([m for m in MODALITIES if m != mod])
        pred_info = sentinel.predictors[mod][full_key]
        sorted_others = sorted(m for m in MODALITIES if m != mod)
        for ep_seq in train_ep_seqs:
            std_seq = {
                m: (np.asarray(ep_seq[m], dtype=np.float64) - sentinel.mean[m]) / sentinel.std[m]
                for m in MODALITIES
            }
            arr = std_seq[mod][2:]
            if len(arr) >= 4:
                d1_list.append(np.linalg.norm(arr[1:] - arr[:-1], axis=1))
                d2_list.append(np.linalg.norm(arr[2:] - 2.0 * arr[1:-1] + arr[:-2], axis=1))
            X_seq = np.hstack([std_seq[m][2:] for m in sorted_others])
            res_seq = arr - (X_seq @ pred_info["W"].T + pred_info["b"])
            ev = np.zeros(6, dtype=np.float64)
            for row in res_seq:
                ev = sentinel.ewma_alpha * row + (1.0 - sentinel.ewma_alpha) * ev
                ewma_list.append(float(np.linalg.norm(ev)))

        if d1_list:
            p99_d1 = float(np.percentile(np.concatenate(d1_list), 99.5))
            sentinel.delta_rms[mod] = max(sentinel.delta_rms[mod], p99_d1 * 1.15)
        if d2_list:
            p99_d2 = float(np.percentile(np.concatenate(d2_list), 99.5))
            sentinel.roughness_rms[mod] = max(sentinel.roughness_rms[mod], p99_d2 * 1.15)
        if ewma_list:
            p99_ewma = float(np.percentile(ewma_list, 99.5))
            sentinel.ewma_norm_ref[mod] = max(sentinel.ewma_norm_ref[mod], p99_ewma * 1.15)

        for key_sub, info in sentinel.predictors[mod].items():
            # Ensure NIS threshold accommodates real slalom pillar encounters cleanly while catching +/-3.4σ faults
            info["nis_ref"] = max(float(info["nis_ref"]), 28.0)

    sentinel.save(art_dir / "sentinel_calibration.json")

    # Disjoint episode val fold inside train episodes (0..13 fit, 14..17 val)
    fit_eps = [e for e in train_eps if e < 14]
    val_eps = [e for e in train_eps if e >= 14]
    fit_idx_raw = np.where(np.isin(ep_ids, fit_eps))[0]
    val_idx = np.where(np.isin(ep_ids, val_eps))[0]

    # Balance class weights via training-only oversampling (never touches val, cal, or test)
    bal_pos = _balance_indices(y[fit_idx_raw], seed=PHYSICS_SEED)
    fit_idx = fit_idx_raw[bal_pos]

    x_train = _stack_standardized(raw_by_mod, mean_by_mod, std_by_mod, fit_idx)
    y_train = y[fit_idx]
    x_val = _stack_standardized(raw_by_mod, mean_by_mod, std_by_mod, val_idx)
    y_val = y[val_idx]

    cal_idx = np.where(cal_mask)[0]
    test_idx = np.where(test_mask)[0]
    x_cal = _stack_standardized(raw_by_mod, mean_by_mod, std_by_mod, cal_idx)
    y_cal = y[cal_idx]
    x_test = _stack_standardized(raw_by_mod, mean_by_mod, std_by_mod, test_idx)
    y_test = y[test_idx]

    # 4. Train DECFNetwork, NaiveEarlyFusionMLP, and ModDropMLP
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decf_model, train_telemetry = train_decf_model(
        x_train, y_train, x_val, y_val, epochs=epochs, batch_size=96, device=dev
    )
    naive_model = train_naive_early_fusion(x_train, y_train, epochs=epochs, batch_size=96, device=dev)
    moddrop_mlp_model = train_moddrop_mlp(x_train, y_train, epochs=epochs, batch_size=96, device=dev)

    ckpt_payload = {
        "state_dict": {k: v.detach().cpu() for k, v in decf_model.state_dict().items()},
        "config": {
            "num_modalities": decf_model.num_modalities,
            "feat_dim": decf_model.feat_dim,
            "num_classes": decf_model.num_classes,
            "d_model": decf_model.d_model,
            "num_bottlenecks": decf_model.num_bottlenecks,
            "nhead": decf_model.nhead,
            "global_evidence_scale": decf_model.global_evidence_scale,
        },
        "domain": "DRONE_GAZEBO",
        "class_names": DRONE_CLASS_NAMES,
        "training_telemetry": train_telemetry,
    }
    torch.save(ckpt_payload, art_dir / "decf_model.pt")

    # 5. Calibrate 15-subset Mondrian & Marginal Split-CP on Calibration episodes (18..23)
    mondrian = MondrianConformalCalibrator(alpha=0.10, lam=0.25).fit(
        decf_model, x_cal, y_cal, device=dev
    )
    marginal_cp = MarginalSplitConformalBaseline(alpha=0.10).fit(
        decf_model, x_cal, y_cal, device=dev
    )
    save_conformal_artifacts(
        mondrian=mondrian,
        marginal_baseline=marginal_cp,
        path=art_dir / "conformal_quantiles.json",
    )

    # 6. Held-out Test episode evaluation (24..29)
    ablation = evaluate_ablation(
        decf_model,
        naive_model,
        mondrian,
        marginal_cp,
        x_test,
        y_test,
        device=dev,
        moddrop_mlp=moddrop_mlp_model,
    )

    pipeline_cpu = SenseFusionPipeline.from_artifacts(artifacts_dir=art_dir, device="cpu")
    recal_bench, latency_bench = _evaluate_drone_recalibration_and_latency(
        pipeline_cpu, raw_by_mod, y, ep_ids, test_eps
    )

    results = {
        "physics_hash": "gazebo-jetty-10.5.0-drone-v1",
        "domain": "DRONE_GAZEBO",
        "class_names": DRONE_CLASS_NAMES,
        "split_counts": split_counts,
        "training_telemetry": train_telemetry,
        "ablation": ablation,
        "recalibration": recal_bench,
        "latency": latency_bench,
    }
    (art_dir / "benchmark_results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    _write_eval_report(art_dir / "drone_eval_report.md", results, split_counts, len(y))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Train Gazebo Drone-Domain DECF + Mondrian model")
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--artifacts-dir", type=Path, default=DEFAULT_ART_DIR)
    parser.add_argument("--epochs", type=int, default=55)
    args = parser.parse_args()

    res = train_and_evaluate(data_path=args.data, art_dir=args.artifacts_dir, epochs=args.epochs)
    print(Path(args.artifacts_dir / "drone_eval_report.md").read_text(encoding="utf-8"))
    return 0 if res else 1


if __name__ == "__main__":
    sys.exit(main())
