"""End-to-end training, conformal calibration, and ablation benchmark for DECF."""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from backend.core.config import ARTIFACTS_DIR, MODALITIES, NUM_CLASSES, NUM_MODALITIES, PHYSICS_SEED
from backend.core.conformal import (
    MarginalSplitConformalBaseline,
    MondrianConformalCalibrator,
    all_nonempty_masks,
    mask_to_key,
    save_conformal_artifacts,
)
from backend.core.contracts import FaultSpec, FaultType, ModalityName, RecalibrationStage
from backend.core.decf_model import DECFNetwork, decf_loss, sample_moddrop_batch
from backend.core.fault_injector import ChaosFaultInjector, scenario_multi_degradation_cascade
from backend.core.pipeline import SenseFusionPipeline
from backend.core.sentinel import SensorHealthSentinel
from backend.core.simulator import CoupledEnvironmentSimulator


def _set_deterministic(seed: int = PHYSICS_SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class NaiveEarlyFusionMLP(nn.Module):
    """Standard early-fusion MLP baseline trained WITHOUT ModDrop (zero-imputes missing)."""

    def __init__(self, in_dim: int = 24, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(160, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.shape[0], -1))


class ModDropMLP(nn.Module):
    """Matched-capacity ModDrop MLP baseline (softmax + CE, NO evidential/conformal/recon)."""

    def __init__(self, in_dim: int = 28, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 256),
            nn.LayerNorm(256),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Linear(128, 64),
            nn.GELU(),
            nn.Linear(64, num_classes),
        )

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        inp = torch.cat([x.reshape(x.shape[0], -1), mask], dim=-1)
        return self.net(inp)


def _to_mod_tensor(x_by_mod: dict[str, np.ndarray]) -> np.ndarray:
    """Stack dict[mod -> (N, 6)] into (N, 4, 6)."""
    return np.stack([x_by_mod[m] for m in MODALITIES], axis=1).astype(np.float32)


def train_decf_model(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    epochs: int = 45,
    batch_size: int = 128,
    lr: float = 2e-3,
    device: torch.device | None = None,
) -> tuple[DECFNetwork, dict[str, Any]]:
    """Train DECFNetwork with ModDrop, GIML degradation, and heteroscedastic LOO recon."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DECFNetwork().to(dev)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    train_ds = TensorDataset(
        torch.from_numpy(x_train),
        torch.from_numpy(y_train.astype(np.int64)),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    x_val_t = torch.from_numpy(x_val).to(dev)
    y_val_t = torch.from_numpy(y_val.astype(np.int64)).to(dev)

    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    history: list[dict[str, float]] = []

    t_start = time.perf_counter()
    for epoch in range(epochs):
        model.train()
        ep_loss = 0.0
        n_batches = 0
        for xb, yb in train_loader:
            xb = xb.to(dev)
            yb = yb.to(dev)
            x_noisy, w_used = sample_moddrop_batch(xb, p_keep=0.55, degrade_prob=0.20)

            optimizer.zero_grad(set_to_none=True)
            out = model(x_noisy, w_used)

            # Sample 1 modality per batch for explicit leave-one-out heteroscedastic recon
            m_loo = int(torch.randint(0, NUM_MODALITIES, (1,)).item())
            w_loo = torch.ones((xb.shape[0], NUM_MODALITIES), device=dev, dtype=xb.dtype)
            w_loo[:, m_loo] = 0.0
            x_loo = xb.clone()
            x_loo[:, m_loo, :] = 0.0
            out_loo = model(x_loo, w_loo)
            loo_tuple = (
                m_loo,
                out_loo["mu_hat"][:, m_loo, :],
                out_loo["log_var_hat"][:, m_loo, :],
            )

            losses = decf_loss(
                out,
                x_clean=xb,
                y=yb,
                w_used=w_used,
                epoch=epoch,
                kl_anneal_epochs=15,
                kl_max_weight=0.02,
                loo_outputs=loo_tuple,
            )
            losses["total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ep_loss += float(losses["total"].item())
            n_batches += 1

        scheduler.step()

        # Validation on full + random partial mask
        model.eval()
        with torch.no_grad():
            w_full = torch.ones((x_val_t.shape[0], NUM_MODALITIES), device=dev)
            val_full = model(x_val_t, w_full)
            val_acc_full = float((val_full["probs"].argmax(dim=-1) == y_val_t).float().mean().item())

            rng_val = torch.Generator(device=dev).manual_seed(1234)
            w_part = (torch.rand((x_val_t.shape[0], NUM_MODALITIES), generator=rng_val, device=dev) < 0.6).float()
            zero_rows = w_part.sum(dim=1) == 0
            w_part[zero_rows, 0] = 1.0
            val_part = model(x_val_t * w_part.unsqueeze(-1), w_part)
            val_loss = float(
                decf_loss(val_part, x_val_t, y_val_t, w_part, epoch=epoch)["total"].item()
            )
            val_acc_part = float((val_part["probs"].argmax(dim=-1) == y_val_t).float().mean().item())

        history.append(
            {
                "epoch": epoch + 1,
                "train_loss": ep_loss / max(1, n_batches),
                "val_loss": val_loss,
                "val_acc_full": val_acc_full,
                "val_acc_part": val_acc_part,
            }
        )
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    train_time = time.perf_counter() - t_start
    if best_state is not None:
        model.load_state_dict({k: v.to(dev) for k, v in best_state.items()})
    model.eval()

    if dev.type == "cuda":
        peak_mem_mb = float(torch.cuda.max_memory_allocated(dev) / (1024.0 * 1024.0))
        gpu_name = torch.cuda.get_device_name(dev)
    else:
        peak_mem_mb = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0)
        gpu_name = "cpu"

    telemetry = {
        "training_time_sec": round(train_time, 3),
        "epochs": epochs,
        "param_count": int(param_count),
        "device": str(dev),
        "gpu_name": gpu_name,
        "pytorch_version": str(torch.__version__),
        "peak_memory_mb": round(peak_mem_mb, 2),
        "best_val_loss": round(best_val_loss, 5),
        "final_val_acc_full": round(history[-1]["val_acc_full"], 4),
        "final_val_acc_part": round(history[-1]["val_acc_part"], 4),
    }
    return model, telemetry


def train_naive_early_fusion(
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 45,
    batch_size: int = 128,
    device: torch.device | None = None,
) -> NaiveEarlyFusionMLP:
    """Train matched-capacity standard early-fusion MLP WITHOUT ModDrop."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NaiveEarlyFusionMLP().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    return model


def train_moddrop_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    epochs: int = 45,
    batch_size: int = 128,
    device: torch.device | None = None,
) -> ModDropMLP:
    """Train matched-capacity ModDropMLP using identical ModDrop schedule + standard CE."""
    dev = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = ModDropMLP().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    ds = TensorDataset(torch.from_numpy(x_train), torch.from_numpy(y_train.astype(np.int64)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True)

    model.train()
    for _ in range(epochs):
        for xb, yb in loader:
            xb, yb = xb.to(dev), yb.to(dev)
            x_noisy, w_used = sample_moddrop_batch(xb, p_keep=0.55, degrade_prob=0.20)
            opt.zero_grad(set_to_none=True)
            logits = model(x_noisy, w_used)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            opt.step()
        sched.step()
    model.eval()
    return model


@torch.no_grad()
def evaluate_ablation(
    decf: DECFNetwork,
    naive: NaiveEarlyFusionMLP,
    mondrian: MondrianConformalCalibrator,
    marginal_cp: MarginalSplitConformalBaseline,
    x_test: np.ndarray,
    y_test: np.ndarray,
    device: torch.device,
    moddrop_mlp: ModDropMLP | None = None,
) -> dict[str, Any]:
    """Run full 15-subset conformal + accuracy + vacuity + reconstruction ablation on test."""
    x_t = torch.from_numpy(x_test).to(device)
    n_test = len(y_test)

    per_subset: dict[str, dict[str, Any]] = {}
    max_missing_vac_err = 0.0

    for mask in all_nonempty_masks(NUM_MODALITIES):
        key = mask_to_key(mask)
        w_b = torch.tensor(mask, dtype=torch.float32, device=device).unsqueeze(0).expand(n_test, -1)
        x_masked = torch.where(w_b.unsqueeze(-1) > 0, x_t, torch.zeros_like(x_t))

        out = decf(x_masked, w_b)
        probs = out["probs"].detach().cpu().numpy()
        vacs = out["vacuity"].detach().cpu().numpy()
        mod_vacs = out["modality_vacuities"].detach().cpu().numpy()

        decf_preds = probs.argmax(axis=1)
        decf_acc = float(np.mean(decf_preds == y_test))

        # Naive early fusion zero-imputes missing modalities
        naive_probs = F.softmax(naive(x_masked), dim=-1).detach().cpu().numpy()
        naive_acc = float(np.mean(naive_probs.argmax(axis=1) == y_test))

        # Fair ModDrop MLP baseline (same ModDrop schedule, standard softmax + CE)
        if moddrop_mlp is not None:
            md_probs = F.softmax(moddrop_mlp(x_masked, w_b), dim=-1).detach().cpu().numpy()
            md_acc = float(np.mean(md_probs.argmax(axis=1) == y_test))
            md_conf = float(np.mean(md_probs.max(axis=1)))
        else:
            md_acc = naive_acc
            md_conf = float(np.mean(naive_probs.max(axis=1)))

        # Conformal sets
        decf_sets = mondrian.predict_sets_batch(probs, vacs, mask)
        marg_sets = marginal_cp.predict_sets_batch(probs)

        decf_cov = float(np.mean([y_test[i] in decf_sets[i] for i in range(n_test)]))
        decf_size = float(np.mean([len(s) for s in decf_sets]))
        marg_cov = float(np.mean([y_test[i] in marg_sets[i] for i in range(n_test)]))
        marg_size = float(np.mean([len(s) for s in marg_sets]))

        mean_mod_vacs = {
            MODALITIES[idx]: float(np.mean(mod_vacs[:, idx])) for idx in range(NUM_MODALITIES)
        }
        for idx in range(NUM_MODALITIES):
            if mask[idx] == 0:
                err = abs(mean_mod_vacs[MODALITIES[idx]] - 1.0)
                max_missing_vac_err = max(max_missing_vac_err, err)

        per_subset[key] = {
            "mask": list(mask),
            "active_sensors": int(sum(mask)),
            "decf_accuracy": round(decf_acc, 4),
            "naive_accuracy": round(naive_acc, 4),
            "moddrop_mlp_accuracy": round(md_acc, 4),
            "moddrop_mlp_mean_max_prob": round(md_conf, 4),
            "decf_coverage": round(decf_cov, 4),
            "decf_avg_set_size": round(decf_size, 4),
            "marginal_cp_coverage": round(marg_cov, 4),
            "marginal_cp_avg_set_size": round(marg_size, 4),
            "mean_vacuity": round(float(np.mean(vacs)), 4),
            "per_modality_vacuity": {k: round(v, 5) for k, v in mean_mod_vacs.items()},
        }

    all_decf_covs = [v["decf_coverage"] for v in per_subset.values()]
    partial_subsets = [v for k, v in per_subset.items() if k != "1111"]
    full_stats = per_subset["1111"]

    decf_partial_cov = float(np.mean([v["decf_coverage"] for v in partial_subsets]))
    marg_partial_cov = float(np.mean([v["marginal_cp_coverage"] for v in partial_subsets]))

    decf_gap = abs(full_stats["decf_coverage"] - decf_partial_cov)
    marg_gap = abs(full_stats["marginal_cp_coverage"] - marg_partial_cov)
    gap_ratio = marg_gap / max(decf_gap, 1e-6)

    vac_by_count = {}
    for cnt in (4, 3, 2, 1):
        vals = [v["mean_vacuity"] for v in per_subset.values() if v["active_sensors"] == cnt]
        vac_by_count[str(cnt)] = round(float(np.mean(vals)), 5)

    # Cross-modal reconstruction benchmark (drop 1 modality at a time)
    recon_by_mod: dict[str, dict[str, float]] = {}
    all_abs_errs: list[np.ndarray] = []
    all_sigmas: list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    all_mus: list[np.ndarray] = []

    for idx, mod in enumerate(MODALITIES):
        mask_loo = [1, 1, 1, 1]
        mask_loo[idx] = 0
        w_loo = torch.tensor(mask_loo, dtype=torch.float32, device=device).unsqueeze(0).expand(n_test, -1)
        x_loo = torch.where(w_loo.unsqueeze(-1) > 0, x_t, torch.zeros_like(x_t))
        out_loo = decf(x_loo, w_loo)
        mu_hat = out_loo["mu_hat"][:, idx, :].detach().cpu().numpy()
        sig_hat = out_loo["sigma_hat"][:, idx, :].detach().cpu().numpy()
        target = x_test[:, idx, :]

        decf_rmse = float(np.sqrt(np.mean((target - mu_hat) ** 2)))
        zero_rmse = float(np.sqrt(np.mean(target**2)))
        rel_gain_pct = 100.0 * (zero_rmse - decf_rmse) / max(zero_rmse, 1e-8)

        abs_err = np.abs(target - mu_hat)
        cov90 = float(np.mean(abs_err <= 1.64485 * sig_hat))
        corr = float(np.corrcoef(abs_err.ravel(), sig_hat.ravel())[0, 1])

        recon_by_mod[mod] = {
            "decf_rmse": round(decf_rmse, 4),
            "zero_impute_rmse": round(zero_rmse, 4),
            "rmse_reduction_pct": round(rel_gain_pct, 2),
            "interval_90_coverage": round(cov90, 4),
            "error_sigma_pearson_r": round(corr, 4),
        }
        all_abs_errs.append(abs_err.ravel())
        all_sigmas.append(sig_hat.ravel())
        all_targets.append(target.ravel())
        all_mus.append(mu_hat.ravel())

    mean_decf_rmse = float(np.mean([v["decf_rmse"] for v in recon_by_mod.values()]))
    mean_zero_rmse = float(np.mean([v["zero_impute_rmse"] for v in recon_by_mod.values()]))
    overall_rmse_reduction_pct = 100.0 * (mean_zero_rmse - mean_decf_rmse) / max(mean_zero_rmse, 1e-8)
    overall_cov90 = float(
        np.mean(np.concatenate(all_abs_errs) <= 1.64485 * np.concatenate(all_sigmas))
    )
    overall_corr = float(
        np.corrcoef(np.concatenate(all_abs_errs), np.concatenate(all_sigmas))[0, 1]
    )

    decf_mean_partial_acc = float(np.mean([v["decf_accuracy"] for v in partial_subsets]))
    naive_mean_partial_acc = float(np.mean([v["naive_accuracy"] for v in partial_subsets]))
    md_mean_partial_acc = float(np.mean([v["moddrop_mlp_accuracy"] for v in partial_subsets]))
    one_sensor_rows = [v for v in per_subset.values() if v["active_sensors"] == 1]
    md_1s_acc = float(np.mean([v["moddrop_mlp_accuracy"] for v in one_sensor_rows]))
    md_1s_conf = float(np.mean([v["moddrop_mlp_mean_max_prob"] for v in one_sensor_rows]))
    md_overconf = md_1s_conf - md_1s_acc

    return {
        "per_subset": per_subset,
        "summary": {
            "marginal_15subset_coverage": round(float(np.mean(all_decf_covs)), 4),
            "min_subset_coverage": round(float(min(all_decf_covs)), 4),
            "decf_full_coverage": full_stats["decf_coverage"],
            "decf_partial_coverage": round(decf_partial_cov, 4),
            "decf_full_vs_partial_gap": round(decf_gap, 4),
            "marginal_cp_full_coverage": full_stats["marginal_cp_coverage"],
            "marginal_cp_partial_coverage": round(marg_partial_cov, 4),
            "marginal_cp_full_vs_partial_gap": round(marg_gap, 4),
            "conformal_gap_reduction_factor": round(gap_ratio, 2),
            "decf_full_accuracy": full_stats["decf_accuracy"],
            "decf_mean_partial_accuracy": round(decf_mean_partial_acc, 4),
            "naive_full_accuracy": full_stats["naive_accuracy"],
            "naive_mean_partial_accuracy": round(naive_mean_partial_acc, 4),
            "moddrop_mlp_full_accuracy": full_stats["moddrop_mlp_accuracy"],
            "moddrop_mlp_partial_accuracy": round(md_mean_partial_acc, 4),
            "moddrop_mlp_1sensor_accuracy": round(md_1s_acc, 4),
            "moddrop_mlp_1sensor_mean_confidence": round(md_1s_conf, 4),
            "moddrop_mlp_overconfidence_on_missing": round(md_overconf, 4),
            "partial_accuracy_gain_pp": round(100.0 * (decf_mean_partial_acc - naive_mean_partial_acc), 2),
            "vacuity_by_sensor_count": vac_by_count,
            "missing_modality_vacuity_max_error": round(max_missing_vac_err, 6),
        },
        "reconstruction": {
            "per_modality": recon_by_mod,
            "mean_decf_rmse": round(mean_decf_rmse, 4),
            "mean_zero_impute_rmse": round(mean_zero_rmse, 4),
            "overall_rmse_reduction_pct": round(overall_rmse_reduction_pct, 2),
            "overall_interval_90_coverage": round(overall_cov90, 4),
            "overall_error_sigma_pearson_r": round(overall_corr, 4),
        },
    }


def evaluate_recalibration_benchmark(
    pipeline: SenseFusionPipeline,
    sim: CoupledEnvironmentSimulator,
) -> dict[str, Any]:
    """Benchmark 3-Stage Recalibration Handshake vs Naive Raw Snap-Back."""
    pipeline.reset()
    specs = [
        FaultSpec(
            modality=ModalityName.vision,
            fault_type=FaultType.HARD_DROPOUT,
            severity=1.0,
            start_step=60,
            end_step=149,
            post_recovery_bias=1.5,
        )
    ]
    inj = ChaosFaultInjector(specs)
    frames = list(inj.inject_stream(sim.stream_episode(length=250, seed=707)))

    vision_std = pipeline.std_by_mod["vision"]
    vision_mean = pipeline.mean_by_mod["vision"]

    observed_stages: list[str] = []
    naive_series: list[np.ndarray] = []
    decf_series: list[np.ndarray] = []
    oracle_series: list[np.ndarray] = []

    for f in frames:
        res = pipeline.process_frame(f)
        rec = res.reconstructions["vision"]
        st_name = rec.recalibration_stage.value
        if not observed_stages or observed_stages[-1] != st_name:
            observed_stages.append(st_name)

        oracle_norm = (np.asarray(f.oracle_clean_features["vision"]) - vision_mean) / vision_std
        oracle_series.append(oracle_norm)

        # Naive raw snap-back: zero-impute when unavailable, raw returning sample immediately at step 150
        if f.samples["vision"].available and f.samples["vision"].values is not None:
            naive_norm = (np.asarray(f.samples["vision"].values) - vision_mean) / vision_std
        else:
            naive_norm = np.zeros(6, dtype=np.float64)
        naive_series.append(naive_norm)
        decf_series.append(np.asarray(rec.values, dtype=np.float64))

    naive_arr = np.stack(naive_series, axis=0)
    decf_arr = np.stack(decf_series, axis=0)
    oracle_arr = np.stack(oracle_series, axis=0)

    # Post-ramp bias error (steps 165..249)
    naive_post_rmse = float(np.sqrt(np.mean((naive_arr[165:] - oracle_arr[165:]) ** 2)))
    decf_post_rmse = float(np.sqrt(np.mean((decf_arr[165:] - oracle_arr[165:]) ** 2)))
    bias_reduction_pct = 100.0 * (naive_post_rmse - decf_post_rmse) / max(naive_post_rmse, 1e-8)

    # Max frame-to-frame step jump during re-entry window (steps 149..170)
    naive_jumps = np.linalg.norm(naive_arr[150:171] - naive_arr[149:170], axis=1)
    decf_jumps = np.linalg.norm(decf_arr[150:171] - decf_arr[149:170], axis=1)
    naive_max_jump = float(np.max(naive_jumps))
    decf_max_jump = float(np.max(decf_jumps))
    jump_reduction_pct = 100.0 * (naive_max_jump - decf_max_jump) / max(naive_max_jump, 1e-8)

    return {
        "stage_sequence": observed_stages,
        "naive_post_recovery_rmse": round(naive_post_rmse, 4),
        "decf_post_recovery_rmse": round(decf_post_rmse, 4),
        "post_recovery_bias_reduction_pct": round(bias_reduction_pct, 2),
        "naive_max_reentry_jump": round(naive_max_jump, 4),
        "decf_max_reentry_jump": round(decf_max_jump, 4),
        "step_jump_reduction_pct": round(jump_reduction_pct, 2),
    }


def evaluate_pipeline_latency(
    pipeline: SenseFusionPipeline,
    sim: CoupledEnvironmentSimulator,
) -> dict[str, float]:
    """Measure end-to-end single-frame SenseFusionPipeline latency over 300 frames."""
    pipeline.reset()
    inj = ChaosFaultInjector(scenario_multi_degradation_cascade())
    frames = list(inj.inject_stream(sim.stream_episode(length=300, seed=808)))

    latencies: list[float] = []
    for idx, f in enumerate(frames):
        res = pipeline.process_frame(f)
        if idx >= 5:  # skip warmup frames
            latencies.append(res.inference_latency_ms)

    return {
        "p50_latency_ms": round(float(np.percentile(latencies, 50)), 3),
        "p95_latency_ms": round(float(np.percentile(latencies, 95)), 3),
        "mean_latency_ms": round(float(np.mean(latencies)), 3),
    }


def run_training_and_benchmark(artifacts_dir: Path | None = None) -> dict[str, Any]:
    """Execute full Batch 2 training, calibration, ablation, and save all artifacts."""
    _set_deterministic(PHYSICS_SEED)
    art_dir = artifacts_dir or ARTIFACTS_DIR
    art_dir.mkdir(parents=True, exist_ok=True)

    sim = CoupledEnvironmentSimulator()
    splits = sim.generate_dataset_splits(
        n_train=4000,
        n_val=800,
        n_cal=1500,
        n_test=1500,
        seq_len=1,
        save_stats=True,
        stats_path=art_dir / "dataset_stats.json",
    )

    # Ensure Sentinel calibration exists and is fresh
    clean_eps = [
        {
            m: np.array([f.samples[m].values for f in sim.stream_episode(length=200, seed=5000 + s)])
            for m in MODALITIES
        }
        for s in range(5)
    ]
    sentinel = SensorHealthSentinel().fit(
        splits["train"]["X_raw_by_modality"],
        episode_sequences=clean_eps,
        save_path=art_dir / "sentinel_calibration.json",
    )

    x_train = _to_mod_tensor(splits["train"]["X_by_modality"])
    y_train = splits["train"]["y"]
    x_val = _to_mod_tensor(splits["val"]["X_by_modality"])
    y_val = splits["val"]["y"]
    x_cal = _to_mod_tensor(splits["cal"]["X_by_modality"])
    y_cal = splits["cal"]["y"]
    x_test = _to_mod_tensor(splits["test"]["X_by_modality"])
    y_test = splits["test"]["y"]

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    decf_model, train_telemetry = train_decf_model(
        x_train, y_train, x_val, y_val, epochs=45, device=dev
    )
    naive_model = train_naive_early_fusion(x_train, y_train, epochs=45, device=dev)
    moddrop_mlp_model = train_moddrop_mlp(x_train, y_train, epochs=45, device=dev)

    # Save DECF checkpoint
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
        "physics_hash": sim.physics_hash,
        "training_telemetry": train_telemetry,
    }
    torch.save(ckpt_payload, art_dir / "decf_model.pt")

    # Fit Mondrian (15 subsets) and Marginal Split-CP baseline on cal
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

    # Real-time CPU pipeline evaluation (matches live serving path)
    pipeline_cpu = SenseFusionPipeline.from_artifacts(artifacts_dir=art_dir, device="cpu")
    recal_bench = evaluate_recalibration_benchmark(pipeline_cpu, sim)
    latency_bench = evaluate_pipeline_latency(pipeline_cpu, sim)

    results = {
        "physics_hash": sim.physics_hash,
        "training_telemetry": train_telemetry,
        "ablation": ablation,
        "recalibration": recal_bench,
        "latency": latency_bench,
    }
    (art_dir / "benchmark_results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8"
    )
    return results


if __name__ == "__main__":
    res = run_training_and_benchmark()
    print(json.dumps(
        {
            "training_telemetry": res["training_telemetry"],
            "ablation_summary": res["ablation"]["summary"],
            "reconstruction": res["ablation"]["reconstruction"],
            "recalibration": res["recalibration"],
            "latency": res["latency"],
        },
        indent=2,
    ))
