"""
Encoder modules for the Multimodal Autoencoder (MMAE).

Three sub-networks:
  1. EncoderTUD   — processes the TUD vector y_T  (dim 3K=276 → 10)
  2. EncoderAtm   — processes the atmospheric state y_A (dim 3p=120 → 15)
  3. JointEncoder — merges both branches and produces latent μ and σ

Layer sizes follow the paper exactly.

References
----------
Westing et al. (2021), Section III-A, Figure 2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class EncoderTUD(nn.Module):
    """
    Encoder branch for the TUD vector y_T.

    Architecture
    ------------
    Linear(3K, 25) → ELU → Linear(25, 10) → ELU

    Parameters
    ----------
    input_dim : int
        Dimension of the TUD vector (default 276 = 3×92).
    """

    def __init__(self, input_dim: int = 276):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 25)
        self.fc2 = nn.Linear(25, 10)

    def forward(self, y_t: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        y_t : torch.Tensor, shape (B, 3K)

        Returns
        -------
        h_t : torch.Tensor, shape (B, 10)
        """
        h = F.elu(self.fc1(y_t))
        h = F.elu(self.fc2(h))
        return h


class EncoderAtm(nn.Module):
    """
    Encoder branch for the atmospheric state vector y_A.

    Architecture
    ------------
    Linear(3p, 20) → ELU → Linear(20, 15) → ELU

    Parameters
    ----------
    input_dim : int
        Dimension of the atmospheric state vector (default 120 = 3×40).
    """

    def __init__(self, input_dim: int = 120):
        super().__init__()
        self.fc1 = nn.Linear(input_dim, 20)
        self.fc2 = nn.Linear(20, 15)

    def forward(self, y_a: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        y_a : torch.Tensor, shape (B, 3p)

        Returns
        -------
        h_a : torch.Tensor, shape (B, 15)
        """
        h = F.elu(self.fc1(y_a))
        h = F.elu(self.fc2(h))
        return h


class JointEncoder(nn.Module):
    """
    Joint encoder that fuses both branches and outputs latent parameters.

    Architecture
    ------------
    Linear(25, 16) → ELU → Linear(16, 10) → ELU
    ├→ Linear(10, c) → identity     → μ
    └→ Linear(10, c) → ELU(·) + 1  → σ   (always > 0)

    Parameters
    ----------
    latent_dim : int
        Dimension of the latent space c (default 6).
    """

    def __init__(self, latent_dim: int = 6):
        super().__init__()
        self.fc1 = nn.Linear(25, 16)
        self.fc2 = nn.Linear(16, 10)
        self.fc_mu    = nn.Linear(10, latent_dim)
        self.fc_sigma = nn.Linear(10, latent_dim)

    def forward(self, h_t: torch.Tensor,
                h_a: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        h_t : torch.Tensor, shape (B, 10)
            Output of EncoderTUD.
        h_a : torch.Tensor, shape (B, 15)
            Output of EncoderAtm.

        Returns
        -------
        mu : torch.Tensor, shape (B, c)
            Latent mean.
        sigma : torch.Tensor, shape (B, c)
            Latent std (guaranteed > 0).
        """
        h = torch.cat([h_t, h_a], dim=-1)  # (B, 25)
        h = F.elu(self.fc1(h))              # (B, 16)
        h = F.elu(self.fc2(h))              # (B, 10)

        mu    = self.fc_mu(h)                         # (B, c) linear
        sigma = F.elu(self.fc_sigma(h)) + 1.0         # (B, c) always > 0

        return mu, sigma


# ===================================================================
# Tests
# ===================================================================

def _test_encoders():
    B = 8
    enc_t = EncoderTUD(276)
    enc_a = EncoderAtm(120)
    enc_j = JointEncoder(6)

    y_t = torch.randn(B, 276)
    y_a = torch.randn(B, 120)

    h_t = enc_t(y_t)
    assert h_t.shape == (B, 10), f"EncoderTUD output: {h_t.shape}"

    h_a = enc_a(y_a)
    assert h_a.shape == (B, 15), f"EncoderAtm output: {h_a.shape}"

    mu, sigma = enc_j(h_t, h_a)
    assert mu.shape == (B, 6), f"mu shape: {mu.shape}"
    assert sigma.shape == (B, 6), f"sigma shape: {sigma.shape}"
    assert torch.all(sigma > 0), "sigma must be strictly positive"

    print(f"[TEST] EncoderTUD: {y_t.shape} → {h_t.shape} ✓")
    print(f"[TEST] EncoderAtm: {y_a.shape} → {h_a.shape} ✓")
    print(f"[TEST] JointEncoder: mu={mu.shape}, sigma={sigma.shape}, "
          f"sigma_min={sigma.min():.4f} ✓")
    print("[TEST] All encoder tests PASSED")


if __name__ == "__main__":
    _test_encoders()