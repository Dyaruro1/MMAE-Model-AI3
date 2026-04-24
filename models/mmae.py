"""
Multimodal Autoencoder (MMAE) — complete model.

Combines EncoderTUD, EncoderAtm, JointEncoder, and FullDecoder into
a single nn.Module with:
  - forward() for training (returns reconstructions + latent params)
  - encode()  for inference (returns μ, σ, z)
  - generate() for sampling (decoder only)
  - latent_traversal() for interpretability (Figure 14)

References
----------
Westing et al. (2021), Sections III-A and III-B.
"""

import torch
import torch.nn as nn
from typing import Tuple, Dict, Optional

from models.encoders import EncoderTUD, EncoderAtm, JointEncoder
from models.decoders import FullDecoder


class MMAE(nn.Module):
    """
    Multimodal Autoencoder for joint TUD/atmospheric state representation.

    Parameters
    ----------
    tud_dim : int
        Dimension of TUD input vector (default 276 = 3×92).
    atm_dim : int
        Dimension of atmospheric state vector (default 120 = 3×40).
    latent_dim : int
        Latent space dimension c (default 6).
    """

    def __init__(self, tud_dim: int = 276, atm_dim: int = 120,
                 latent_dim: int = 6):
        super().__init__()

        self.tud_dim    = tud_dim
        self.atm_dim    = atm_dim
        self.latent_dim = latent_dim

        # Encoder branches
        self.encoder_tud = EncoderTUD(tud_dim)
        self.encoder_atm = EncoderAtm(atm_dim)
        self.joint_encoder = JointEncoder(latent_dim)

        # Full decoder (independently usable)
        self.decoder = FullDecoder(latent_dim, tud_dim, atm_dim)

    # ------------------------------------------------------------------
    # Reparameterization trick
    # ------------------------------------------------------------------

    @staticmethod
    def reparameterize(mu: torch.Tensor,
                       sigma: torch.Tensor) -> torch.Tensor:
        """
        Sample z = μ + σ ⊙ ε,  where ε ~ N(0, I).

        Parameters
        ----------
        mu : torch.Tensor, shape (B, c)
        sigma : torch.Tensor, shape (B, c)

        Returns
        -------
        z : torch.Tensor, shape (B, c)
        """
        eps = torch.randn_like(sigma)
        return mu + sigma * eps

    # ------------------------------------------------------------------
    # Encode
    # ------------------------------------------------------------------

    def encode(self, y_t: torch.Tensor,
               y_a: torch.Tensor) -> Tuple[torch.Tensor,
                                            torch.Tensor,
                                            torch.Tensor]:
        """
        Encode both modalities → (μ, σ, z).

        Parameters
        ----------
        y_t : torch.Tensor, shape (B, 3K)
        y_a : torch.Tensor, shape (B, 3p)

        Returns
        -------
        mu : torch.Tensor, shape (B, c)
        sigma : torch.Tensor, shape (B, c)
        z : torch.Tensor, shape (B, c)
        """
        h_t = self.encoder_tud(y_t)
        h_a = self.encoder_atm(y_a)
        mu, sigma = self.joint_encoder(h_t, h_a)
        z = self.reparameterize(mu, sigma)
        return mu, sigma, z

    # ------------------------------------------------------------------
    # Decode (independent)
    # ------------------------------------------------------------------

    def generate(self, z: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Decode from latent z — usable without the encoder.

        Parameters
        ----------
        z : torch.Tensor, shape (B, c)

        Returns
        -------
        y_t_hat : torch.Tensor, shape (B, 3K)
        y_a_hat : torch.Tensor, shape (B, 3p)
        """
        return self.decoder(z)

    # ------------------------------------------------------------------
    # Forward (full VAE)
    # ------------------------------------------------------------------

    def forward(self, y_t: torch.Tensor,
                y_a: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Full forward pass: encode → sample → decode.

        Parameters
        ----------
        y_t : torch.Tensor, shape (B, 3K)
        y_a : torch.Tensor, shape (B, 3p)

        Returns
        -------
        outputs : dict with keys
            'y_t_hat' : reconstructed TUD, shape (B, 3K)
            'y_a_hat' : reconstructed atm state, shape (B, 3p)
            'mu'      : latent mean, shape (B, c)
            'sigma'   : latent std, shape (B, c)
            'z'       : latent sample, shape (B, c)
        """
        mu, sigma, z = self.encode(y_t, y_a)
        y_t_hat, y_a_hat = self.decoder(z)

        return {
            'y_t_hat': y_t_hat,
            'y_a_hat': y_a_hat,
            'mu':      mu,
            'sigma':   sigma,
            'z':       z,
        }

    # ------------------------------------------------------------------
    # Latent traversal (Figure 14)
    # ------------------------------------------------------------------

    @torch.no_grad()
    def latent_traversal(self, z_base: torch.Tensor,
                         component_idx: int,
                         n_steps: int = 21,
                         z_range: Tuple[float, float] = (-2.0, 2.0)
                         ) -> Dict[str, torch.Tensor]:
        """
        Vary one latent component while keeping the rest fixed.

        Parameters
        ----------
        z_base : torch.Tensor, shape (1, c) or (c,)
            Base latent vector.
        component_idx : int
            Which latent component to vary (0 ≤ idx < c).
        n_steps : int
            Number of steps in the traversal.
        z_range : tuple of float
            (min, max) range for the varied component.

        Returns
        -------
        result : dict with keys
            'z_values'  : torch.Tensor, shape (n_steps,) — values of
                          the varied component
            'y_t_hat'   : torch.Tensor, shape (n_steps, 3K)
            'y_a_hat'   : torch.Tensor, shape (n_steps, 3p)
        """
        if z_base.dim() == 1:
            z_base = z_base.unsqueeze(0)

        z_vals = torch.linspace(z_range[0], z_range[1], n_steps,
                                device=z_base.device)

        z_batch = z_base.expand(n_steps, -1).clone()
        z_batch[:, component_idx] = z_vals

        y_t_hat, y_a_hat = self.decoder(z_batch)

        return {
            'z_values': z_vals,
            'y_t_hat':  y_t_hat,
            'y_a_hat':  y_a_hat,
        }

    # ------------------------------------------------------------------
    # Save / load helpers
    # ------------------------------------------------------------------

    def save(self, path: str):
        """Save model state dict + config."""
        torch.save({
            'state_dict': self.state_dict(),
            'config': {
                'tud_dim':    self.tud_dim,
                'atm_dim':    self.atm_dim,
                'latent_dim': self.latent_dim,
            }
        }, path)

    @classmethod
    def load(cls, path: str,
             device: Optional[torch.device] = None) -> 'MMAE':
        """Load model from checkpoint."""
        ckpt = torch.load(path, map_location=device)
        cfg = ckpt['config']
        model = cls(cfg['tud_dim'], cfg['atm_dim'], cfg['latent_dim'])
        model.load_state_dict(ckpt['state_dict'])
        if device is not None:
            model = model.to(device)
        return model

    def count_parameters(self) -> int:
        """Return total number of trainable parameters."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


# ===================================================================
# Tests
# ===================================================================

def _test_mmae():
    B = 16
    model = MMAE(tud_dim=276, atm_dim=120, latent_dim=6)
    print(f"[INFO] MMAE parameters: {model.count_parameters()}")

    y_t = torch.randn(B, 276)
    y_a = torch.randn(B, 120)

    # Forward
    out = model(y_t, y_a)
    assert out['y_t_hat'].shape == (B, 276)
    assert out['y_a_hat'].shape == (B, 120)
    assert out['mu'].shape == (B, 6)
    assert out['sigma'].shape == (B, 6)
    assert out['z'].shape == (B, 6)
    assert torch.all(out['sigma'] > 0)
    print("[TEST] forward() shapes correct ✓")

    # Encode
    mu, sigma, z = model.encode(y_t, y_a)
    assert mu.shape == (B, 6)
    print("[TEST] encode() ✓")

    # Generate (decoder only)
    z_rand = torch.randn(4, 6)
    yt_gen, ya_gen = model.generate(z_rand)
    assert yt_gen.shape == (4, 276)
    assert ya_gen.shape == (4, 120)
    print("[TEST] generate() ✓")

    # Latent traversal
    z_base = torch.zeros(1, 6)
    trav = model.latent_traversal(z_base, component_idx=0, n_steps=11)
    assert trav['y_t_hat'].shape == (11, 276)
    assert trav['y_a_hat'].shape == (11, 120)
    assert trav['z_values'].shape == (11,)
    print("[TEST] latent_traversal() ✓")

    # Save/load
    import tempfile, os
    with tempfile.NamedTemporaryFile(suffix='.pt', delete=False) as f:
        path = f.name
    model.save(path)
    model2 = MMAE.load(path)
    out2 = model2(y_t, y_a)
    diff = (out['y_t_hat'] - out2['y_t_hat']).abs().max().item()
    # Differences can arise from stochastic z, so compare deterministic parts
    mu2, sigma2, _ = model2.encode(y_t, y_a)
    assert (mu - mu2).abs().max().item() < 1e-5
    os.unlink(path)
    print("[TEST] save/load round-trip ✓")

    print(f"\n[TEST] All MMAE tests PASSED "
          f"(total params: {model.count_parameters()})")

# Add this method to the MMAE class in models/mmae.py

@torch.no_grad()
def encode_tud_only(self, y_t: torch.Tensor,
                         y_a_dummy: Optional[torch.Tensor] = None
                         ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Encode using only the TUD modality.

        For inference when atmospheric state is unavailable.
        Uses zeros for the atmospheric branch.

        Parameters
        ----------
        y_t : torch.Tensor, shape (B, 3K)
        y_a_dummy : torch.Tensor, optional
            If None, uses zeros for the atmospheric branch.

        Returns
        -------
        mu, sigma, z : torch.Tensor
        """
        B = y_t.shape[0]
        if y_a_dummy is None:
            y_a_dummy = torch.zeros(B, self.atm_dim, device=y_t.device)
        return self.encode(y_t, y_a_dummy)

@torch.no_grad()
def reconstruct_from_tud(self, y_t: torch.Tensor
                          ) -> Dict[str, torch.Tensor]:
    """
    Full encode-decode cycle using only TUD input.
    Useful for atmospheric compensation: given observed TUD,
    reconstruct the atmospheric state.
    Parameters
    ----------
    y_t : torch.Tensor, shape (B, 3K)
    Returns
    -------
    outputs : dict with 'y_t_hat', 'y_a_hat', 'mu', 'sigma', 'z'
    """
    mu, sigma, z = self.encode_tud_only(y_t)
    y_t_hat, y_a_hat = self.decoder(z)
    return {
        'y_t_hat': y_t_hat,
        'y_a_hat': y_a_hat,
        'mu': mu,
        'sigma': sigma,
        'z': z,
    }
def get_decoder_for_mdac(self) -> 'FullDecoder':
    """
    Return the decoder module for use by the MDAC network.
    The returned decoder is a standalone nn.Module that maps
    z ∈ R^c → (ŷ_T, ŷ_A).
    Returns
    -------
    decoder : FullDecoder
        Standalone decoder module with frozen or trainable weights.
    """
    return self.decoder

if __name__ == "__main__":
    _test_mmae()