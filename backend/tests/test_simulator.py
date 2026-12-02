"""Unit tests for CoupledEnvironmentSimulator."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from backend.core.config import MODALITIES, NUM_CLASSES, STEP_INTERVAL_MS
from backend.core.simulator import CoupledEnvironmentSimulator


def test_dataset_splits_shapes_balance_and_scaler(tmp_path: Path) -> None:
    sim = CoupledEnvironmentSimulator()
    stats_file = tmp_path / "dataset_stats.json"
    splits = sim.generate_dataset_splits(
        n_train=4000,
        n_val=800,
        n_cal=1500,
        n_test=1500,
        seq_len=1,
        save_stats=True,
        stats_path=stats_file,
    )

    assert stats_file.exists()
    saved = json.loads(stats_file.read_text(encoding="utf-8"))
    assert saved["physics_hash"] == sim.physics_hash

    expected_sizes = {"train": 4000, "val": 800, "cal": 1500, "test": 1500}
    for name, n_items in expected_sizes.items():
        sp = splits[name]
        assert sp["X"].shape == (n_items, 24)
        assert sp["X_raw"].shape == (n_items, 24)
        assert sp["y"].shape == (n_items,)
        assert sp["latent"].shape == (n_items, 6)
        assert sp["physics_hash"] == sim.physics_hash

        probs = np.bincount(sp["y"], minlength=NUM_CLASSES) / n_items
        assert probs.min() >= 0.15, f"{name} min class share too low: {probs}"
        assert probs.max() <= 0.25, f"{name} max class share too high: {probs}"

    # Verify standardization fit strictly on train
    assert np.allclose(splits["train"]["X"].mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(splits["train"]["X"].std(axis=0), 1.0, atol=1e-6)

    # Verify cal and test trajectories differ while sharing exact physics hash
    assert splits["cal"]["physics_hash"] == splits["test"]["physics_hash"]
    assert not np.allclose(splits["cal"]["X"], splits["test"]["X"])


def test_windowed_dataset_generation() -> None:
    sim = CoupledEnvironmentSimulator()
    splits = sim.generate_dataset_splits(
        n_train=200,
        n_val=50,
        n_cal=50,
        n_test=50,
        seq_len=8,
        save_stats=False,
    )
    assert splits["train"]["X"].shape == (200, 8, 24)
    assert splits["test"]["X_by_modality"]["vision"].shape == (50, 8, 6)


def test_cross_modal_predictability_bounds() -> None:
    sim = CoupledEnvironmentSimulator()
    splits = sim.generate_dataset_splits(save_stats=False)

    for mod in MODALITIES:
        others = [m for m in MODALITIES if m != mod]
        X_tr = np.hstack([splits["train"]["X_by_modality"][m] for m in others])
        Y_tr = splits["train"]["X_by_modality"][mod]
        X_te = np.hstack([splits["test"]["X_by_modality"][m] for m in others])
        Y_te = splits["test"]["X_by_modality"][mod]
        reg = Ridge(alpha=1.0).fit(X_tr, Y_tr)
        r2 = float(r2_score(Y_te, reg.predict(X_te)))
        assert 0.65 < r2 < 0.98, f"{mod} R^2={r2:.4f} outside (0.65, 0.98)"


def test_stream_episode_determinism_and_timestamps() -> None:
    sim = CoupledEnvironmentSimulator()
    ep1 = list(sim.stream_episode(length=120, seed=101))
    ep2 = list(sim.stream_episode(length=120, seed=101))

    assert len(ep1) == 120
    assert ep1[0].timestamp_ms == 0
    assert ep1[15].timestamp_ms == 15 * STEP_INTERVAL_MS
    assert ep1[42].samples["audio"].values == ep2[42].samples["audio"].values
    assert ep1[42].oracle_clean_features["vision"] == ep1[42].samples["vision"].values
