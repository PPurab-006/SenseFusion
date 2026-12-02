"""Degradation-Aware Evidential Conformal Fusion (DECF) PyTorch architecture."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from backend.core.config import FEATURES_PER_MODALITY, NUM_CLASSES, NUM_MODALITIES


class ModalityEncoder(nn.Module):
    """Per-modality residual MLP encoder mapping 6D features -> 64D token."""

    def __init__(self, in_dim: int = FEATURES_PER_MODALITY, d_model: int = 64) -> None:
        super().__init__()
        self.skip = nn.Linear(in_dim, d_model)
        self.net = nn.Sequential(
            nn.Linear(in_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Linear(d_model, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class ReliabilityTransformerLayer(nn.Module):
    """Pre-LN Transformer block supporting key-wise reliability attention bias."""

    def __init__(
        self,
        d_model: int = 64,
        nhead: int = 4,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.nhead = nhead
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=nhead,
            dropout=dropout,
            batch_first=True,
        )
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, dim_feedforward),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_feedforward, d_model),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, attn_bias: Optional[torch.Tensor] = None) -> torch.Tensor:
        # x: (B, L, D), attn_bias: (B * nhead, L, L)
        h = self.norm1(x)
        attn_out, _ = self.attn(
            h,
            h,
            h,
            attn_mask=attn_bias,
            need_weights=False,
        )
        x = x + self.drop1(attn_out)
        x = x + self.ffn(self.norm2(x))
        return x


class HeteroscedasticReconstructor(nn.Module):
    """Cross-modal reconstructor outputting (mu_hat, log_var_hat) in R^6."""

    def __init__(
        self,
        in_dim: int = 128,
        out_dim: int = FEATURES_PER_MODALITY,
        log_var_min: float = -4.0,
        log_var_max: float = 2.5,
    ) -> None:
        super().__init__()
        self.log_var_min = log_var_min
        self.log_var_max = log_var_max
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, 96),
            nn.LayerNorm(96),
            nn.GELU(),
            nn.Linear(96, 64),
            nn.LayerNorm(64),
            nn.GELU(),
        )
        self.head = nn.Linear(64, out_dim * 2)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        feat = self.trunk(h)
        raw = self.head(feat)
        mu, log_var = raw.chunk(2, dim=-1)
        log_var = torch.clamp(log_var, min=self.log_var_min, max=self.log_var_max)
        sigma = torch.exp(0.5 * log_var)
        return mu, log_var, sigma


class EvidentialHead(nn.Module):
    """Dirichlet evidence head producing non-negative evidence e_k >= 0."""

    def __init__(self, d_model: int = 64, num_classes: int = NUM_CLASSES) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
        )

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return F.softplus(self.net(h))


def alpha_to_opinion(alpha: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Convert Dirichlet alpha (B, K) -> (belief b (B, K), vacuity u (B, 1), S (B, 1))."""
    num_classes = alpha.shape[-1]
    strength = alpha.sum(dim=-1, keepdim=True)
    belief = (alpha - 1.0) / torch.clamp(strength, min=1e-6)
    vacuity = float(num_classes) / torch.clamp(strength, min=1e-6)
    return belief, vacuity, strength


def dempster_combine_two(
    b_a: torch.Tensor,
    u_a: torch.Tensor,
    b_b: torch.Tensor,
    u_b: torch.Tensor,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact Subjective Logic / Dempster-Shafer combination rule for two opinions."""
    sum_ba = b_a.sum(dim=-1, keepdim=True)
    sum_bb = b_b.sum(dim=-1, keepdim=True)
    agree_diag = (b_a * b_b).sum(dim=-1, keepdim=True)
    conflict = torch.clamp(sum_ba * sum_bb - agree_diag, min=0.0, max=1.0 - eps)

    denom = torch.clamp(1.0 - conflict, min=eps) + eps
    b_fused = (b_a * b_b + b_a * u_b + b_b * u_a) / denom
    u_fused = (u_a * u_b) / denom
    # Normalize slight numerical drift so sum(b) + u == 1
    total = torch.clamp(b_fused.sum(dim=-1, keepdim=True) + u_fused, min=eps)
    b_fused = b_fused / total
    u_fused = u_fused / total
    return b_fused, u_fused, conflict


class DECFNetwork(nn.Module):
    """Degradation-Aware Evidential Conformal Fusion Network."""

    def __init__(
        self,
        num_modalities: int = NUM_MODALITIES,
        feat_dim: int = FEATURES_PER_MODALITY,
        num_classes: int = NUM_CLASSES,
        d_model: int = 64,
        num_bottlenecks: int = 4,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 128,
        dropout: float = 0.1,
        global_evidence_scale: float = 0.5,
    ) -> None:
        super().__init__()
        self.num_modalities = num_modalities
        self.feat_dim = feat_dim
        self.num_classes = num_classes
        self.d_model = d_model
        self.num_bottlenecks = num_bottlenecks
        self.nhead = nhead
        self.global_evidence_scale = global_evidence_scale

        self.encoders = nn.ModuleList(
            [ModalityEncoder(feat_dim, d_model) for _ in range(num_modalities)]
        )
        self.missing_tokens = nn.Parameter(torch.zeros(num_modalities, d_model))
        self.modality_ids = nn.Parameter(torch.zeros(num_modalities, d_model))
        self.bottleneck_tokens = nn.Parameter(torch.zeros(num_bottlenecks, d_model))
        nn.init.normal_(self.missing_tokens, std=0.02)
        nn.init.normal_(self.modality_ids, std=0.02)
        nn.init.normal_(self.bottleneck_tokens, std=0.02)

        self.fusion_layers = nn.ModuleList(
            [
                ReliabilityTransformerLayer(
                    d_model=d_model,
                    nhead=nhead,
                    dim_feedforward=dim_feedforward,
                    dropout=dropout,
                )
                for _ in range(num_layers)
            ]
        )
        self.fusion_norm = nn.LayerNorm(d_model)

        self.reconstructors = nn.ModuleList(
            [
                HeteroscedasticReconstructor(
                    in_dim=d_model * 2,
                    out_dim=feat_dim,
                )
                for _ in range(num_modalities)
            ]
        )

        self.modality_heads = nn.ModuleList(
            [EvidentialHead(d_model, num_classes) for _ in range(num_modalities)]
        )
        self.global_head = EvidentialHead(d_model, num_classes)

    def _build_attention_bias(self, w: torch.Tensor) -> torch.Tensor:
        """Build key-wise attention bias tensor of shape (B * nhead, L, L)."""
        bsz = w.shape[0]
        seq_len = self.num_bottlenecks + self.num_modalities
        # 0.0 for bottleneck keys, log(clamp(w_m, 1e-4)) for modality keys
        bn_bias = torch.zeros(bsz, self.num_bottlenecks, device=w.device, dtype=w.dtype)
        mod_bias = torch.log(torch.clamp(w, min=1e-4))
        key_bias = torch.cat([bn_bias, mod_bias], dim=-1)  # (B, L)
        # Broadcast across query positions and heads -> (B * nhead, L, L)
        attn_bias = key_bias.unsqueeze(1).expand(bsz, seq_len, seq_len)
        attn_bias = attn_bias.repeat_interleave(self.nhead, dim=0)
        return attn_bias

    def forward(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
    ) -> dict[str, Any]:
        """Forward pass.

        Args:
            x: Standardized feature tensor of shape (B, 4, 6). May contain NaNs
               where w == 0; masked cleanly before any arithmetic.
            w: Continuous reliability tensor of shape (B, 4) in [0.0, 1.0].
        """
        bsz = x.shape[0]
        w_clamped = torch.clamp(w, min=0.0, max=1.0)
        active_mask = (w_clamped > 0.0).unsqueeze(-1)  # (B, 4, 1)
        # Safe isolation: replace non-finite or w==0 entries with 0.0 BEFORE encoding
        x_safe = torch.where(active_mask & torch.isfinite(x), x, torch.zeros_like(x))

        raw_h: list[torch.Tensor] = []
        gated_tokens: list[torch.Tensor] = []
        for m in range(self.num_modalities):
            h_m = self.encoders[m](x_safe[:, m, :])  # (B, d_model)
            w_m = w_clamped[:, m : m + 1]            # (B, 1)
            miss_m = self.missing_tokens[m].unsqueeze(0).expand(bsz, -1)
            id_m = self.modality_ids[m].unsqueeze(0).expand(bsz, -1)
            h_tilde = w_m * h_m + (1.0 - w_m) * miss_m + id_m
            raw_h.append(h_m)
            gated_tokens.append(h_tilde)

        mod_seq = torch.stack(gated_tokens, dim=1)  # (B, 4, d_model)
        bn_seq = self.bottleneck_tokens.unsqueeze(0).expand(bsz, -1, -1)
        tokens = torch.cat([bn_seq, mod_seq], dim=1)  # (B, 8, d_model)

        attn_bias = self._build_attention_bias(w_clamped)
        for layer in self.fusion_layers:
            tokens = layer(tokens, attn_bias=attn_bias)
        tokens = self.fusion_norm(tokens)

        h_bn = tokens[:, : self.num_bottlenecks, :].mean(dim=1)  # (B, d_model)

        # Heteroscedastic reconstructions conditioned on global bottleneck + modality id
        mu_hats: list[torch.Tensor] = []
        log_var_hats: list[torch.Tensor] = []
        sigma_hats: list[torch.Tensor] = []
        for m in range(self.num_modalities):
            id_m = self.modality_ids[m].unsqueeze(0).expand(bsz, -1)
            dec_in = torch.cat([h_bn, id_m], dim=-1)
            mu_m, lv_m, sig_m = self.reconstructors[m](dec_in)
            mu_hats.append(mu_m)
            log_var_hats.append(lv_m)
            sigma_hats.append(sig_m)

        mu_hat = torch.stack(mu_hats, dim=1)            # (B, 4, 6)
        log_var_hat = torch.stack(log_var_hats, dim=1)  # (B, 4, 6)
        sigma_hat = torch.stack(sigma_hats, dim=1)      # (B, 4, 6)

        # Per-modality Dirichlet opinions
        mod_alphas: list[torch.Tensor] = []
        mod_vacuities: list[torch.Tensor] = []
        mod_beliefs: list[torch.Tensor] = []
        for m in range(self.num_modalities):
            w_m = w_clamped[:, m : m + 1]
            ev_m = self.modality_heads[m](raw_h[m]) * w_m
            alpha_m = ev_m + 1.0
            b_m, u_m, _ = alpha_to_opinion(alpha_m)
            mod_alphas.append(alpha_m)
            mod_beliefs.append(b_m)
            mod_vacuities.append(u_m)

        # Exact iterative Dempster-Shafer fusion across the 4 modalities
        b_comb = mod_beliefs[0]
        u_comb = mod_vacuities[0]
        conflicts: list[torch.Tensor] = []
        for m in range(1, self.num_modalities):
            b_comb, u_comb, c_step = dempster_combine_two(
                b_comb, u_comb, mod_beliefs[m], mod_vacuities[m]
            )
            conflicts.append(c_step)

        # Fuse with global bottleneck opinion (scaled moderately to keep vacuity sharp)
        w_mean = w_clamped.mean(dim=-1, keepdim=True)
        ev_global = self.global_head(h_bn) * w_mean * self.global_evidence_scale
        alpha_global = ev_global + 1.0
        b_global, u_global, _ = alpha_to_opinion(alpha_global)
        b_final, u_final, c_global = dempster_combine_two(b_comb, u_comb, b_global, u_global)
        conflicts.append(c_global)

        avg_conflict = torch.stack(conflicts, dim=0).mean(dim=0).squeeze(-1)  # (B,)

        u_final_clamped = torch.clamp(u_final, min=1e-4)
        S_final = float(self.num_classes) / u_final_clamped
        alpha_final = b_final * S_final + 1.0
        probs = alpha_final / torch.clamp(alpha_final.sum(dim=-1, keepdim=True), min=1e-6)
        vacuity = (float(self.num_classes) / torch.clamp(alpha_final.sum(dim=-1, keepdim=True), min=1e-6)).squeeze(-1)

        return {
            "alpha": alpha_final,                                     # (B, K)
            "probs": probs,                                           # (B, K)
            "vacuity": vacuity,                                       # (B,)
            "conflict": avg_conflict,                                 # (B,)
            "modality_alphas": torch.stack(mod_alphas, dim=1),        # (B, 4, K)
            "modality_vacuities": torch.cat(mod_vacuities, dim=-1),   # (B, 4)
            "alpha_global": alpha_global,                             # (B, K)
            "mu_hat": mu_hat,                                         # (B, 4, 6)
            "log_var_hat": log_var_hat,                               # (B, 4, 6)
            "sigma_hat": sigma_hat,                                   # (B, 4, 6)
            "h_global": h_bn,                                         # (B, d_model)
        }

    def reconstruct_leave_one_out(
        self,
        x: torch.Tensor,
        w: torch.Tensor,
        target_m: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Reconstruct modality `target_m` strictly from the surviving modalities."""
        w_loo = w.clone()
        w_loo[:, target_m] = 0.0
        x_loo = x.clone()
        x_loo[:, target_m, :] = 0.0
        out = self.forward(x_loo, w_loo)
        return out["mu_hat"][:, target_m, :], out["sigma_hat"][:, target_m, :]


def evidential_mse_kl_loss(
    alpha: torch.Tensor,
    targets: torch.Tensor,
    kl_weight: float = 0.0,
) -> torch.Tensor:
    """Evidential MSE + Dirichlet variance + annealed KL-to-uniform loss."""
    num_classes = alpha.shape[-1]
    y_onehot = F.one_hot(targets, num_classes=num_classes).to(dtype=alpha.dtype)
    S = torch.clamp(alpha.sum(dim=-1, keepdim=True), min=1e-6)
    probs = alpha / S

    err = (y_onehot - probs) ** 2
    var = probs * (1.0 - probs) / (S + 1.0)
    mse_var = (err + var).sum(dim=-1)

    if kl_weight > 0.0:
        alpha_tilde = y_onehot + (1.0 - y_onehot) * alpha
        S_tilde = alpha_tilde.sum(dim=-1, keepdim=True)
        kl = (
            torch.lgamma(S_tilde)
            - math.lgamma(float(num_classes))
            - torch.lgamma(alpha_tilde).sum(dim=-1, keepdim=True)
            + ((alpha_tilde - 1.0) * (torch.digamma(alpha_tilde) - torch.digamma(S_tilde))).sum(
                dim=-1, keepdim=True
            )
        ).squeeze(-1)
        return (mse_var + kl_weight * kl).mean()

    return mse_var.mean()


def gaussian_nll_loss(
    target: torch.Tensor,
    mu: torch.Tensor,
    log_var: torch.Tensor,
) -> torch.Tensor:
    """Elementwise heteroscedastic Gaussian NLL."""
    inv_var = torch.exp(-log_var)
    return 0.5 * ((target - mu) ** 2 * inv_var + log_var)


def decf_loss(
    outputs: dict[str, Any],
    x_clean: torch.Tensor,
    y: torch.Tensor,
    w_used: torch.Tensor,
    epoch: int = 0,
    kl_anneal_epochs: int = 15,
    kl_max_weight: float = 0.02,
    aux_edl_weight: float = 0.5,
    recon_weight: float = 0.4,
    loo_outputs: Optional[tuple[int, torch.Tensor, torch.Tensor]] = None,
) -> dict[str, torch.Tensor]:
    """Composite DECF training loss combining EDL, aux heads, and recon NLL."""
    anneal = min(1.0, float(epoch + 1) / float(max(1, kl_anneal_epochs)))
    kl_w = kl_max_weight * anneal

    main_edl = evidential_mse_kl_loss(outputs["alpha"], y, kl_weight=kl_w)

    # Auxiliary unimodal EDL losses on active modalities
    mod_alphas = outputs["modality_alphas"]  # (B, 4, K)
    aux_losses = []
    for m in range(mod_alphas.shape[1]):
        active = w_used[:, m] > 0.0
        if active.any():
            aux_losses.append(
                evidential_mse_kl_loss(mod_alphas[active, m, :], y[active], kl_weight=kl_w)
            )
    aux_edl = (
        torch.stack(aux_losses).mean()
        if aux_losses
        else torch.tensor(0.0, device=y.device)
    )

    # Heteroscedastic reconstruction loss focused on dropped/degraded modalities
    nll_all = gaussian_nll_loss(x_clean, outputs["mu_hat"], outputs["log_var_hat"])  # (B, 4, 6)
    corrupted_mask = (w_used < 0.99).unsqueeze(-1).to(dtype=nll_all.dtype)
    n_corrupted = corrupted_mask.sum() * float(x_clean.shape[-1])
    if n_corrupted > 0:
        recon_corrupted = (nll_all * corrupted_mask).sum() / n_corrupted
    else:
        recon_corrupted = nll_all.mean()

    # Additional leave-one-out reconstruction calibration loss (0.2 weight)
    if loo_outputs is not None:
        m_loo, mu_loo, lv_loo = loo_outputs
        recon_loo = gaussian_nll_loss(x_clean[:, m_loo, :], mu_loo, lv_loo).mean()
        recon_loss = recon_corrupted + 0.2 * recon_loo
    else:
        recon_loss = recon_corrupted

    total = main_edl + aux_edl_weight * aux_edl + recon_weight * recon_loss
    return {
        "total": total,
        "main_edl": main_edl.detach(),
        "aux_edl": aux_edl.detach(),
        "recon_nll": recon_loss.detach(),
    }


def sample_moddrop_batch(
    x_clean: torch.Tensor,
    p_keep: float = 0.55,
    degrade_prob: float = 0.20,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply ModDrop + continuous GIML degradation to a clean training batch."""
    bsz, n_mod, feat_dim = x_clean.shape
    device = x_clean.device

    # Sample binary masks from Bernoulli(p_keep), rejecting all-zero rows
    mask = (torch.rand((bsz, n_mod), device=device) < p_keep).to(dtype=x_clean.dtype)
    all_zero = mask.sum(dim=1) == 0
    if all_zero.any():
        rand_idx = torch.randint(0, n_mod, (int(all_zero.sum()),), device=device)
        mask[all_zero, rand_idx] = 1.0

    w = mask.clone()
    x_noisy = x_clean.clone()

    # On degrade_prob of active modalities, apply continuous degradation + proportional noise
    active_flags = mask > 0.0
    degrade_flags = active_flags & (torch.rand((bsz, n_mod), device=device) < degrade_prob)
    if degrade_flags.any():
        w_deg = torch.empty((bsz, n_mod), device=device).uniform_(0.30, 0.85)
        w = torch.where(degrade_flags, w_deg, w)
        noise_scale = torch.clamp(1.2 * (1.0 - w), min=0.0).unsqueeze(-1)
        x_noisy = x_noisy + torch.randn_like(x_noisy) * noise_scale * degrade_flags.unsqueeze(-1)

    # Zero out dropped modalities cleanly
    x_noisy = torch.where((w > 0.0).unsqueeze(-1), x_noisy, torch.zeros_like(x_noisy))
    return x_noisy, w
