"""
Decoder modules for the Multimodal Autoencoder (MMAE).

Three sub-networks:
  1. JointDecoder — shared trunk from z (dim c=6 → 16)
  2. DecoderTUD   — reconstructs the TUD vector (16 → 3K=276)
  3. DecoderAtm   — reconstructs the atmospheric state (16 → 3p=120)

The decoder must be usable independently (without the encoder)
for downstream use by the MDAC network.

References
----------
Westing et al. (2021), Section III-A, Figure 2.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class JointDecoder(nn.Module):
    """
    Shared decoder trunk: maps latent z to a shared hidden representation.

    Architecture
    ------------
    Linear(c, 10) → ELU → Linear(10, 16) → ELU

    Parameters
    ----------
    latent_dim : int
        Latent space dimension c (default 6).
    """

    def __init__(self, latent_dim: int = 6):
        super().__init__()
        self.fc1 = nn.Linear(latent_dim, 10)
        self.fc2 = nn.Linear(10, 16)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        z : torch.Tensor, shape (B, c)

        Returns
        -------
        h_shared : torch.Tensor, shape (B, 16)
        """
        h = F.elu(self.fc1(z))
        h = F.elu(self.fc2(h))
        return h


class DecoderTUD(nn.Module):
    """
    TUD reconstruction branch.

    Architecture
    ------------
    Linear(16, 25) → ELU → Linear(25, 3K) → identity

    Parameters
    ----------
    output_dim : int
        Output dimension (default 276 = 3×92).
    """

    def __init__(self, output_dim: int = 276):
        super().__init__()
        self.fc1 = nn.Linear(16, 25)
        self.fc2 = nn.Linear(25, output_dim)

    def forward(self, h_shared: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h_shared : torch.Tensor, shape (B, 16)

        Returns
        -------
        y_t_hat : torch.Tensor, shape (B, 3K)
        """
        h = F.elu(self.fc1(h_shared))
        y_t_hat = self.fc2(h)  # linear output
        return y_t_hat


class DecoderAtm(nn.Module):
    """
    Atmospheric state reconstruction branch.

    Architecture
    ------------
    Linear(16, 20) → ELU → Linear(20, 3p) → identity

    Parameters
    ----------
    output_dim : int
        Output dimension (default 120 = 3×40).
    """

    def __init__(self, output_dim: int = 120):
        super().__init__()
        self.fc1 = nn.Linear(16, 20)
        self.fc2 = nn.Linear(20, output_dim)

    def forward(self, h_shared: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        h_shared : torch.Tensor, shape (B, 16)

        Returns
        -------
        y_a_hat : torch.Tensor, shape (B, 3p)
        """
        h = F.elu(self.fc1(h_shared))
        y_a_hat = self.fc2(h)  # linear output
        return y_a_hat


class FullDecoder(nn.Module):
    """
    Complete decoder: z → (ŷ_T, ŷ_A).

    This module wraps JointDecoder + DecoderTUD + DecoderAtm so that
    the decoder can be used **independently** (e.g., by MDAC).

    Parameters
    ----------
    latent_dim : int
        Latent dimension c.
    tud_dim : int
        TUD output dimension 3K.
    atm_dim : int
        Atmospheric state output dimension 3p.
    """

    def __init__(self, latent_dim: int = 6,
                 tud_dim: int = 276, atm_dim: int = 120):
        super().__init__()
        self.joint_decoder = JointDecoder(latent_dim)
        self.decoder_tud   = DecoderTUD(tud_dim)
        self.decoder_atm   = DecoderAtm(atm_dim)

    def forward(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Parameters
        ----------
        z : torch.Tensor, shape (B, c)

        Returns
        -------
        y_t_hat : torch.Tensor, shape (B, 3K)
        y_a_hat : torch.Tensor, shape (B, 3p)
        """
        h = self.joint_decoder(z)
        y_t_hat = self.decoder_tud(h)
        y_a_hat = self.decoder_atm(h)
        return y_t_hat, y_a_hat


# ===================================================================
# Tests
# ===================================================================

def _test_decoders():
    B = 8
    c = 6

    jd = JointDecoder(c)
    dt = DecoderTUD(276)
    da = DecoderAtm(120)
    fd = FullDecoder(c, 276, 120)

    z = torch.randn(B, c)

    h = jd(z)
    assert h.shape == (B, 16), f"JointDecoder: {h.shape}"

    yt = dt(h)
    assert yt.shape == (B, 276), f"DecoderTUD: {yt.shape}"

    ya = da(h)
    assert ya.shape == (B, 120), f"DecoderAtm: {ya.shape}"

    yt2, ya2 = fd(z)
    assert yt2.shape == (B, 276)
    assert ya2.shape == (B, 120)

    print(f"[TEST] JointDecoder: {z.shape} → {h.shape} ✓")
    print(f"[TEST] DecoderTUD: {h.shape} → {yt.shape} ✓")
    print(f"[TEST] DecoderAtm: {h.shape} → {ya.shape} ✓")
    print(f"[TEST] FullDecoder: {z.shape} → TUD{yt2.shape}, ATM{ya2.shape} ✓")
    print("[TEST] All decoder tests PASSED")


if __name__ == "__main__":
    _test_decoders()