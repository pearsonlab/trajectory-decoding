"""
Sequence autoencoder following Dai & Le (2015) arXiv:1511.01432.
Backbone: Mamba SSM instead of LSTM.

Encoder: input projection → Mamba stack → last-timestep hidden → latent z
Decoder: z repeated T times → Mamba stack → output projection → reconstruction
"""

import torch
import torch.nn as nn

from .mamba import Mamba


class SequenceEncoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 32,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, d_model)
        self.mamba = Mamba(d_model, n_layers, d_state, d_conv, expand)

    def forward(self, x: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x:       (B, T_max, input_dim) — padded sequences
            lengths: (B,) — actual lengths (used to grab last valid timestep)
        Returns:
            z: (B, d_model) — latent representation
        """
        h = self.mamba(self.input_proj(x))        # (B, T, d_model)
        # gather the last valid timestep for each sample
        idx = (lengths - 1).clamp(min=0)          # (B,)
        idx = idx.view(-1, 1, 1).expand(-1, 1, h.shape[-1])
        z = h.gather(1, idx).squeeze(1)           # (B, d_model)
        return z


class SequenceDecoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 32,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.mamba = Mamba(d_model, n_layers, d_state, d_conv, expand)
        self.output_proj = nn.Linear(d_model, input_dim)

    def forward(self, z: torch.Tensor, target_len: int) -> torch.Tensor:
        """
        Args:
            z:          (B, d_model) — latent vector
            target_len: T — number of timesteps to generate
        Returns:
            x_hat: (B, T, input_dim)
        """
        # broadcast-then-decode: repeat z across time
        h = z.unsqueeze(1).expand(-1, target_len, -1)  # (B, T, d_model)
        h = self.mamba(h)
        return self.output_proj(h)                      # (B, T, input_dim)


class SequenceAutoencoder(nn.Module):
    def __init__(
        self,
        input_dim: int,
        d_model: int = 32,
        n_layers: int = 2,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        kwargs = dict(
            input_dim=input_dim,
            d_model=d_model,
            n_layers=n_layers,
            d_state=d_state,
            d_conv=d_conv,
            expand=expand,
        )
        self.encoder = SequenceEncoder(**kwargs)
        self.decoder = SequenceDecoder(**kwargs)

    def forward(
        self, x: torch.Tensor, lengths: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x:       (B, T_max, input_dim)
            lengths: (B,)
        Returns:
            x_hat: (B, T_max, input_dim) — reconstruction
            z:     (B, d_model) — latent
        """
        z = self.encoder(x, lengths)
        x_hat = self.decoder(z, x.shape[1])
        return x_hat, z


def masked_mse_loss(
    x_hat: torch.Tensor,
    x: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """MSE loss averaged over valid (non-padded) timesteps only."""
    B, T, C = x.shape
    mask = torch.arange(T, device=x.device).unsqueeze(0) < lengths.unsqueeze(1)
    mask = mask.unsqueeze(-1).float()          # (B, T, 1)
    loss = ((x_hat - x) ** 2 * mask).sum() / (mask.sum() * C)
    return loss
