"""Unit tests for MondrianConformalCalibrator and MarginalSplitConformalBaseline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from backend.core.config import ARTIFACTS_DIR, MODALITIES
from backend.core.conformal import (
    MarginalSplitConformalBaseline,
    MondrianConformalCalibrator,
    all_nonempty_masks,
    load_conformal_artifacts,
    save_conformal_artifacts,
)
from backend.core.contracts import SensorStatus
from backend.core.decf_model import DECFNetwork
from backend.core.simulator import CoupledEnvironmentSimulator


def test_all_15_masks_enumerated_and_calibrated(tmp_path: Path) -> None:
    masks = all_nonempty_masks(4)
    assert len(masks) == 15
    assert (1, 1, 1, 1) in masks
    assert (0, 0, 0, 0) not in masks

    torch.manual_seed(0)
    model = DECFNetwork().eval()
    rng = np.random.default_rng(0)
    x_cal = rng.normal(size=(120, 4, 6)).astype(np.float32)
    y_cal = rng.integers(0, 5, size=120)

    mondrian = MondrianConformalCalibrator(alpha=0.10, lam=0.25).fit(
        model, x_cal, y_cal, batch_size=32
    )
    marginal = MarginalSplitConformalBaseline(alpha=0.10).fit(
        model, x_cal, y_cal, batch_size=32
    )
    assert len(mondrian.quantiles) == 15

    save_path = tmp_path / "conformal_quantiles.json"
    save_conformal_artifacts(mondrian, marginal, save_path)
    m_loaded, b_loaded = load_conformal_artifacts(save_path)
    assert m_loaded.quantiles == mondrian.quantiles
    assert b_loaded is not None and np.isclose(b_loaded.q_global, marginal.q_global)


def test_conformal_prediction_set_nonempty_and_degraded_guard() -> None:
    mondrian = MondrianConformalCalibrator(alpha=0.10, lam=0.25)
    mondrian.quantiles = {
        "1111": 0.15,
        "0111": 0.45,
        "1110": 0.30,
    }
    mondrian.is_fitted = True

    probs = np.array([0.80, 0.10, 0.05, 0.03, 0.02])
    cset_clean = mondrian.predict_set(probs, vacuity=0.05, mask=[1, 1, 1, 1])
    assert len(cset_clean) >= 1

    # All missing -> full set
    assert mondrian.predict_set(probs, vacuity=1.0, mask=[0, 0, 0, 0]) == [0, 1, 2, 3, 4]

    # Degraded vision conservatively raises effective quantile toward 0111
    q_clean = mondrian.effective_quantile([1, 1, 1, 1])
    q_deg = mondrian.effective_quantile(
        [1, 1, 1, 1],
        weights={m: (0.40 if m == "vision" else 1.0) for m in MODALITIES},
        statuses={m: (SensorStatus.DEGRADED if m == "vision" else SensorStatus.OBSERVED) for m in MODALITIES},
    )
    assert q_deg > q_clean

    # Extreme OOD falls back to singleton argmax
    cset_ood = mondrian.predict_set(np.array([0.30, 0.25, 0.20, 0.15, 0.10]), vacuity=0.95, mask=[1, 1, 1, 1])
    assert cset_ood == [0]


@torch.no_grad()
def test_empirical_coverage_and_set_widening_across_subsets() -> None:
    ckpt = torch.load(ARTIFACTS_DIR / "decf_model.pt", map_location="cpu", weights_only=True)
    model = DECFNetwork(**ckpt["config"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    mondrian, _ = load_conformal_artifacts(ARTIFACTS_DIR / "conformal_quantiles.json")
    sim = CoupledEnvironmentSimulator()
    splits = sim.generate_dataset_splits(n_train=500, n_val=100, n_cal=100, n_test=600, save_stats=False)
    x_test = np.stack([splits["test"]["X_by_modality"][m] for m in MODALITIES], axis=1).astype(np.float32)
    y_test = splits["test"]["y"]

    x_t = torch.from_numpy(x_test)
    avg_sizes: dict[str, float] = {}
    for mask in ([1, 1, 1, 1], [1, 1, 0, 0], [0, 0, 1, 0]):
        w_b = torch.tensor(mask, dtype=torch.float32).unsqueeze(0).expand(len(y_test), -1)
        x_m = torch.where(w_b.unsqueeze(-1) > 0, x_t, torch.zeros_like(x_t))
        out = model(x_m, w_b)
        probs = out["probs"].numpy()
        vacs = out["vacuity"].numpy()
        csets = mondrian.predict_sets_batch(probs, vacs, mask)
        cov = float(np.mean([y_test[i] in csets[i] for i in range(len(y_test))]))
        avg_sz = float(np.mean([len(s) for s in csets]))
        avg_sizes["".join(str(b) for b in mask)] = avg_sz
        assert cov >= 0.85, f"Mask {mask} empirical coverage {cov:.3f} < 0.85"

    assert avg_sizes["0010"] > avg_sizes["1111"]
