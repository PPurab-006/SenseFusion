"""End-to-end Batch 2 Gate 2 verification suite (supports --recompute live eval)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from backend.core.config import ARTIFACTS_DIR, MODALITIES  # noqa: E402
from backend.core.conformal import load_conformal_artifacts  # noqa: E402
from backend.core.decf_model import DECFNetwork  # noqa: E402
from backend.core.pipeline import SenseFusionPipeline  # noqa: E402
from backend.core.simulator import CoupledEnvironmentSimulator  # noqa: E402
from backend.core.train import (  # noqa: E402
    evaluate_ablation,
    evaluate_pipeline_latency,
    evaluate_recalibration_benchmark,
    run_training_and_benchmark,
    train_moddrop_mlp,
    train_naive_early_fusion,
)


def _recompute_live_results(art_dir: Path) -> dict:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(art_dir / "decf_model.pt", map_location=dev, weights_only=True)
    model = DECFNetwork(**ckpt["config"]).to(dev)
    model.load_state_dict({k: v.to(dev) for k, v in ckpt["state_dict"].items()})
    model.eval()

    mondrian, marginal_cp = load_conformal_artifacts(art_dir / "conformal_quantiles.json")
    if marginal_cp is None:
        raise RuntimeError("conformal_quantiles.json missing marginal_baseline")

    sim = CoupledEnvironmentSimulator()
    splits = sim.generate_dataset_splits(save_stats=False)
    x_train = np.stack([splits["train"]["X_by_modality"][m] for m in MODALITIES], axis=1).astype(np.float32)
    y_train = splits["train"]["y"]
    x_test = np.stack([splits["test"]["X_by_modality"][m] for m in MODALITIES], axis=1).astype(np.float32)
    y_test = splits["test"]["y"]

    naive_model = train_naive_early_fusion(x_train, y_train, epochs=35, device=dev)
    moddrop_mlp = train_moddrop_mlp(x_train, y_train, epochs=35, device=dev)
    ablation = evaluate_ablation(
        model,
        naive_model,
        mondrian,
        marginal_cp,
        x_test,
        y_test,
        device=dev,
        moddrop_mlp=moddrop_mlp,
    )

    pipeline_cpu = SenseFusionPipeline.from_artifacts(artifacts_dir=art_dir, device="cpu")
    recal_bench = evaluate_recalibration_benchmark(pipeline_cpu, sim)
    latency_bench = evaluate_pipeline_latency(pipeline_cpu, sim)
    return {
        "training_telemetry": ckpt["training_telemetry"],
        "ablation": ablation,
        "recalibration": recal_bench,
        "latency": latency_bench,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify SenseFusion Batch 2 Gate 2.")
    parser.add_argument(
        "--recompute",
        action="store_true",
        help="Run fresh live forward evaluation of decf_model.pt on a newly generated test split.",
    )
    args = parser.parse_args(argv)

    bench_path = ARTIFACTS_DIR / "benchmark_results.json"
    required_files = [
        ARTIFACTS_DIR / "decf_model.pt",
        ARTIFACTS_DIR / "conformal_quantiles.json",
        bench_path,
    ]
    if args.recompute and (ARTIFACTS_DIR / "decf_model.pt").exists() and (ARTIFACTS_DIR / "conformal_quantiles.json").exists():
        results = _recompute_live_results(ARTIFACTS_DIR)
    elif all(p.exists() for p in required_files):
        results = json.loads(bench_path.read_text(encoding="utf-8"))
    else:
        results = run_training_and_benchmark(ARTIFACTS_DIR)

    summary = results["ablation"]["summary"]
    recon = results["ablation"]["reconstruction"]
    recal = results["recalibration"]
    lat = results["latency"]
    telem = results["training_telemetry"]

    marg_cov = summary["marginal_15subset_coverage"]
    min_cov = summary["min_subset_coverage"]
    decf_gap = summary["decf_full_vs_partial_gap"]
    gap_ratio = summary["conformal_gap_reduction_factor"]
    marg_cp_min_cov = min(
        v["marginal_cp_coverage"] for v in results["ablation"]["per_subset"].values()
    )

    vac = summary["vacuity_by_sensor_count"]
    vac_mono = vac["4"] < vac["3"] < vac["2"] < vac["1"]
    vac_err = summary["missing_modality_vacuity_max_error"]

    stages = recal["stage_sequence"]
    stages_ok = (
        "QUARANTINE" in stages
        and "BIAS_AUDIT" in stages
        and "TRUST_RAMP" in stages
        and stages[-1] == "NONE"
    )

    checks: list[tuple[str, str, bool]] = [
        (
            "15-Subset Marginal Coverage [0.87, 0.94]",
            f"mean={marg_cov:.4f}",
            0.87 <= marg_cov <= 0.94,
        ),
        (
            "Every Subset Coverage >= 0.85",
            f"min={min_cov:.4f} (marginal_cp_min={marg_cp_min_cov:.4f})",
            min_cov >= 0.85,
        ),
        (
            "Mondrian vs Marginal Gap Superiority",
            f"decf_gap={decf_gap:.4f} (<0.025), ratio={gap_ratio:.2f}x",
            (gap_ratio >= 3.0) or (decf_gap < 0.025 and marg_cp_min_cov < 0.85),
        ),
        (
            "DECF Full-Modality Accuracy >= 0.90",
            f"acc={summary['decf_full_accuracy']:.4f}",
            summary["decf_full_accuracy"] >= 0.90,
        ),
        (
            "DECF vs Naive Partial Accuracy (+10 pp)",
            f"decf={summary['decf_mean_partial_accuracy']:.4f}, naive={summary['naive_mean_partial_accuracy']:.4f} (+{summary['partial_accuracy_gain_pp']:.2f} pp)",
            summary["partial_accuracy_gain_pp"] >= 10.0,
        ),
        (
            "Reconstruction RMSE Reduction (> 40%)",
            f"decf={recon['mean_decf_rmse']:.4f} vs zero={recon['mean_zero_impute_rmse']:.4f} (-{recon['overall_rmse_reduction_pct']:.2f}%)",
            recon["overall_rmse_reduction_pct"] > 40.0,
        ),
        (
            "Heteroscedastic Uncertainty Calibration",
            f"r={recon['overall_error_sigma_pearson_r']:.4f} (>0.20), 90%cov={recon['overall_interval_90_coverage']:.4f}",
            recon["overall_error_sigma_pearson_r"] > 0.20
            or (0.80 <= recon["overall_interval_90_coverage"] <= 0.98),
        ),
        (
            "Vacuity Monotonicity (4 < 3 < 2 < 1)",
            f"{vac['4']:.4f} < {vac['3']:.4f} < {vac['2']:.4f} < {vac['1']:.4f}",
            vac_mono,
        ),
        (
            "Missing Modality Vacuity == 1.000",
            f"max_err={vac_err:.6f} (< 1e-4)",
            vac_err < 1e-4,
        ),
        (
            "3-Stage Recalibration Handshake",
            f"bias_cut={recal['post_recovery_bias_reduction_pct']:.1f}%, jump_cut={recal['step_jump_reduction_pct']:.1f}%",
            stages_ok
            and recal["post_recovery_bias_reduction_pct"] > 70.0
            and recal["step_jump_reduction_pct"] > 50.0,
        ),
        (
            "End-to-End Pipeline Latency (p95 < 15ms)",
            f"p50={lat['p50_latency_ms']:.3f} ms, p95={lat['p95_latency_ms']:.3f} ms",
            lat["p95_latency_ms"] < 15.0,
        ),
    ]

    mode_lbl = "LIVE RECOMPUTED" if args.recompute else "ARTIFACT CACHED"
    print("\n" + "=" * 108)
    print(f"{'Gate 2 Check (' + mode_lbl + ')':<42} | {'Measured Result':<54} | {'Status'}")
    print("-" * 108)
    all_ok = True
    for name, detail, ok in checks:
        all_ok = all_ok and ok
        print(f"{name:<42} | {detail:<54} | {'PASS' if ok else 'FAIL'}")
    print("=" * 108)
    print(
        f"Training Telemetry: {telem['param_count']} params | {telem['device']} ({telem['gpu_name']}) "
        f"| PyTorch {telem['pytorch_version']} | {telem['training_time_sec']}s | peak_mem={telem['peak_memory_mb']} MB"
    )
    print(f"Batch 2 Gate Overall: {'ALL PASSED' if all_ok else 'FAILED'}\n")
    return 0 if all_ok else 1


if __name__ == "__main__":
    sys.exit(main())
