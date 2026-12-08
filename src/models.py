"""Deep Autoencoder architecture and baseline anomaly scoring models."""

from __future__ import annotations

from typing import Sequence

import numpy as np
import torch
import torch.nn as nn


class ConditionalDeepAutoencoder(nn.Module):
    """Symmetric Deep Autoencoder with optional un-reconstructed Type conditioning.

    Decision on categorical branch (`Type`):
    `Type` one-hot (`[L, M, H]`) is concatenated to the scaled numeric sensor vector at
    the encoder input and concatenated to the latent bottleneck `z` at the decoder input,
    while the decoder reconstructs only the 5 physical numeric sensors. This lets the
    network learn type-specific normal operating manifolds while keeping reconstruction
    error strictly commensurate across physical sensors (MSE per sensor) for clean
    per-sensor error attribution. When `cond_dim == 0`, it operates as a pure numeric
    autoencoder (used in the numeric-only ablation).
    """

    def __init__(
        self,
        num_dim: int = 5,
        cond_dim: int = 3,
        hidden_dims: Sequence[int] = (32, 16),
        bottleneck_dim: int = 3,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.num_dim = num_dim
        self.cond_dim = cond_dim
        self.hidden_dims = list(hidden_dims)
        self.bottleneck_dim = bottleneck_dim
        self.dropout = dropout

        # Encoder: (num_dim + cond_dim) -> hidden_dims -> bottleneck_dim
        enc_layers: list[nn.Module] = []
        in_dim = num_dim + cond_dim
        for h_dim in self.hidden_dims:
            enc_layers.append(nn.Linear(in_dim, h_dim))
            enc_layers.append(nn.LayerNorm(h_dim))
            enc_layers.append(nn.SiLU())
            if dropout > 0.0:
                enc_layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        enc_layers.append(nn.Linear(in_dim, bottleneck_dim))
        self.encoder = nn.Sequential(*enc_layers)

        # Symmetric Decoder: (bottleneck_dim + cond_dim) -> reversed(hidden_dims) -> num_dim
        dec_layers: list[nn.Module] = []
        in_dim = bottleneck_dim + cond_dim
        for h_dim in reversed(self.hidden_dims):
            dec_layers.append(nn.Linear(in_dim, h_dim))
            dec_layers.append(nn.LayerNorm(h_dim))
            dec_layers.append(nn.SiLU())
            if dropout > 0.0:
                dec_layers.append(nn.Dropout(dropout))
            in_dim = h_dim
        dec_layers.append(nn.Linear(in_dim, num_dim))
        self.decoder = nn.Sequential(*dec_layers)

    def encode(self, x_num: torch.Tensor, x_cond: torch.Tensor | None = None) -> torch.Tensor:
        if self.cond_dim > 0:
            if x_cond is None:
                raise ValueError("x_cond is required when cond_dim > 0")
            enc_in = torch.cat([x_num, x_cond], dim=-1)
        else:
            enc_in = x_num
        return self.encoder(enc_in)

    def decode(self, z: torch.Tensor, x_cond: torch.Tensor | None = None) -> torch.Tensor:
        if self.cond_dim > 0:
            if x_cond is None:
                raise ValueError("x_cond is required when cond_dim > 0")
            dec_in = torch.cat([z, x_cond], dim=-1)
        else:
            dec_in = z
        return self.decoder(dec_in)

    def forward(
        self, x_num: torch.Tensor, x_cond: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.encode(x_num, x_cond)
        recon = self.decode(z, x_cond)
        return recon, z

    @torch.no_grad()
    def reconstruction_errors(
        self, x_num: torch.Tensor, x_cond: torch.Tensor | None = None
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (mean_mse_score, per_sensor_sq_err, x_recon)."""
        self.eval()
        recon, _ = self.forward(x_num, x_cond)
        sq_err = (recon - x_num) ** 2
        mean_score = sq_err.mean(dim=-1)
        return (
            mean_score.cpu().numpy(),
            sq_err.cpu().numpy(),
            recon.cpu().numpy(),
        )
