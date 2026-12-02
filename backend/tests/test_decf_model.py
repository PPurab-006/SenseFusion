"""Unit tests for DECFNetwork, mask isolation, Dempster-Shafer fusion, and losses."""

from __future__ import annotations

import torch

from backend.core.decf_model import (
    DECFNetwork,
    alpha_to_opinion,
    decf_loss,
    dempster_combine_two,
    sample_moddrop_batch,
)


def test_decf_parameter_count_and_forward_shapes() -> None:
    model = DECFNetwork()
    n_params = sum(p.numel() for p in model.parameters())
    assert 120_000 <= n_params <= 350_000

    x = torch.randn(8, 4, 6)
    w = torch.ones(8, 4)
    out = model(x, w)

    assert out["alpha"].shape == (8, 5)
    assert out["probs"].shape == (8, 5)
    assert out["vacuity"].shape == (8,)
    assert out["conflict"].shape == (8,)
    assert out["modality_vacuities"].shape == (8, 4)
    assert out["mu_hat"].shape == (8, 4, 6)
    assert out["sigma_hat"].shape == (8, 4, 6)
    assert torch.allclose(out["probs"].sum(dim=-1), torch.ones(8), atol=1e-5)


def test_strict_mask_isolation_ignores_nan_when_w_zero() -> None:
    model = DECFNetwork().eval()
    x_clean = torch.randn(4, 4, 6)
    x_nan = x_clean.clone()
    x_nan[:, 0, :] = float("nan")
    x_nan[:, 2, :] = float("inf")

    w = torch.tensor([[0.0, 1.0, 0.0, 1.0]] * 4, dtype=torch.float32)

    out_clean = model(x_clean, w)
    out_nan = model(x_nan, w)

    assert torch.all(torch.isfinite(out_nan["probs"]))
    assert torch.all(torch.isfinite(out_nan["mu_hat"]))
    assert torch.allclose(out_clean["probs"], out_nan["probs"], atol=1e-6)
    assert torch.allclose(out_clean["mu_hat"], out_nan["mu_hat"], atol=1e-6)
    # Missing modalities have exact vacuous opinion (u = 1.0)
    assert torch.allclose(out_nan["modality_vacuities"][:, 0], torch.ones(4), atol=1e-6)
    assert torch.allclose(out_nan["modality_vacuities"][:, 2], torch.ones(4), atol=1e-6)


def test_dempster_identity_and_leave_one_out_isolation() -> None:
    b_a = torch.tensor([[0.6, 0.1, 0.0, 0.0, 0.0]])
    u_a = torch.tensor([[0.3]])
    b_vac = torch.zeros_like(b_a)
    u_vac = torch.ones_like(u_a)

    b_out, u_out, conflict = dempster_combine_two(b_a, u_a, b_vac, u_vac)
    assert torch.allclose(b_out, b_a, atol=1e-5)
    assert torch.allclose(u_out, u_a, atol=1e-5)
    assert torch.allclose(conflict, torch.zeros_like(conflict), atol=1e-6)

    model = DECFNetwork().eval()
    x_a = torch.randn(2, 4, 6)
    x_b = x_a.clone()
    x_b[:, 1, :] += 50.0  # corrupt target_m=1
    w = torch.ones(2, 4)

    mu_a, sig_a = model.reconstruct_leave_one_out(x_a, w, target_m=1)
    mu_b, sig_b = model.reconstruct_leave_one_out(x_b, w, target_m=1)
    assert torch.allclose(mu_a, mu_b, atol=1e-6)
    assert torch.allclose(sig_a, sig_b, atol=1e-6)


def test_moddrop_and_decf_loss_backward() -> None:
    model = DECFNetwork()
    x = torch.randn(16, 4, 6)
    y = torch.randint(0, 5, (16,))
    x_noisy, w = sample_moddrop_batch(x, p_keep=0.55, degrade_prob=0.20)
    assert torch.all(w.sum(dim=1) > 0)

    out = model(x_noisy, w)
    losses = decf_loss(out, x, y, w, epoch=5)
    assert torch.isfinite(losses["total"])
    losses["total"].backward()

    grad_norm = sum(p.grad.abs().sum().item() for p in model.parameters() if p.grad is not None)
    assert grad_norm > 0.0
