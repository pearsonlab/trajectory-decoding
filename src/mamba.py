"""
Minimal Mamba SSM in pure PyTorch.

Implements the selective state space model (S6) from:
  Gu & Dao (2023) "Mamba: Linear-Time Sequence Modeling with Selective State Spaces"

This version uses a sequential scan loop so it runs on CPU and Apple MPS
without any custom CUDA extensions.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        rms = x.pow(2).mean(-1, keepdim=True).add(self.eps).sqrt()
        return x / rms * self.weight


class MambaBlock(nn.Module):
    """Single Mamba (S6) layer.

    Args:
        d_model: model dimension (input/output)
        d_state: SSM state dimension N
        d_conv:  local causal conv width
        expand:  inner expansion factor (inner_dim = expand * d_model)
    """

    def __init__(
        self,
        d_model: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state
        self.d_conv = d_conv
        self.expand = expand
        d_inner = expand * d_model

        # input projection: x → (z, x_ssm, B, C, dt)
        # z and x_ssm are both d_inner; B,C are d_state each; dt is d_inner
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)

        self.conv1d = nn.Conv1d(
            d_inner, d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,
            groups=d_inner,
            bias=True,
        )

        self.x_proj = nn.Linear(d_inner, d_state * 2 + d_inner, bias=False)
        self.dt_proj = nn.Linear(d_inner, d_inner, bias=True)

        # A: (d_inner, d_state), initialized in log space → always negative
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0)
        A = A.expand(d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))

        self.D = nn.Parameter(torch.ones(d_inner))  # skip connection

        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, d_model)
        Returns:
            (B, T, d_model)
        """
        residual = x
        x = self.norm(x)

        B, T, _ = x.shape
        d_inner = self.expand * self.d_model

        xz = self.in_proj(x)                         # (B, T, 2*d_inner)
        x_ssm, z = xz.chunk(2, dim=-1)               # each (B, T, d_inner)

        # causal conv over time
        x_ssm = x_ssm.transpose(1, 2)                # (B, d_inner, T)
        x_ssm = self.conv1d(x_ssm)[..., :T]          # trim to T (causal)
        x_ssm = x_ssm.transpose(1, 2)                # (B, T, d_inner)
        x_ssm = F.silu(x_ssm)

        # selective SSM parameters from input
        bcdt = self.x_proj(x_ssm)                    # (B, T, 2*d_state + d_inner)
        B_in, C_in, dt = bcdt.split([self.d_state, self.d_state, d_inner], dim=-1)
        dt = F.softplus(self.dt_proj(dt))             # (B, T, d_inner)

        A = -torch.exp(self.A_log.float())            # (d_inner, d_state)

        # SSM scan (sequential; shape: B, T, d_inner)
        y = self._ssm_scan(x_ssm, dt, A, B_in, C_in)

        y = y + x_ssm * self.D.unsqueeze(0).unsqueeze(0)
        y = y * F.silu(z)                             # gating

        return self.out_proj(y) + residual

    @staticmethod
    def _ssm_scan(
        x: torch.Tensor,
        dt: torch.Tensor,
        A: torch.Tensor,
        B: torch.Tensor,
        C: torch.Tensor,
    ) -> torch.Tensor:
        """Discretised SSM scan via ZOH.

        Args:
            x:  (B, T, D)
            dt: (B, T, D)
            A:  (D, N)  — continuous A (already negated)
            B:  (B, T, N)
            C:  (B, T, N)
        Returns:
            y:  (B, T, D)
        """
        B_batch, T, D = x.shape
        N = A.shape[1]

        # ZOH discretisation
        dA = torch.exp(dt.unsqueeze(-1) * A)          # (B, T, D, N)
        dB = dt.unsqueeze(-1) * B.unsqueeze(2)        # (B, T, D, N)

        h = torch.zeros(B_batch, D, N, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(T):
            h = dA[:, t] * h + dB[:, t] * x[:, t].unsqueeze(-1)  # (B, D, N)
            y_t = (h * C[:, t].unsqueeze(1)).sum(-1)              # (B, D)
            ys.append(y_t)
        return torch.stack(ys, dim=1)                              # (B, T, D)


class Mamba(nn.Module):
    """Stack of MambaBlocks."""

    def __init__(
        self,
        d_model: int,
        n_layers: int,
        d_state: int = 16,
        d_conv: int = 4,
        expand: int = 2,
    ):
        super().__init__()
        self.layers = nn.ModuleList([
            MambaBlock(d_model, d_state, d_conv, expand)
            for _ in range(n_layers)
        ])
        self.norm = RMSNorm(d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, T, d_model)
        Returns:
            (B, T, d_model)
        """
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)
