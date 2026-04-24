"""
Normalization utilities that bridge normalized model I/O with
physics-space loss computation.

The MMAE operates on normalized inputs, but L_T requires physical
TUD values (transmittance in [0,1], radiances in W/(m²·sr·m)).
This module handles the conversion seamlessly.

References
----------
Westing et al. (2021), Section III.
"""

import torch
import numpy as np
from typing import Optional, Dict, Tuple
from data.dataset import StandardScaler


class PhysicsAwareNormalizer:
    """
    Manages normalization/denormalization for both modalities,
    ensuring loss functions can operate in physical space.

    Parameters
    ----------
    scaler_T : StandardScaler
        Fitted scaler for TUD vectors.
    scaler_A : StandardScaler
        Fitted scaler for atmospheric state vectors.
    """

    def __init__(self, scaler_T: StandardScaler,
                 scaler_A: StandardScaler):
        self.scaler_T = scaler_T
        self.scaler_A = scaler_A

        # Pre-compute torch tensors for fast GPU conversion
        self._T_mean: Optional[torch.Tensor] = None
        self._T_std:  Optional[torch.Tensor] = None
        self._A_mean: Optional[torch.Tensor] = None
        self._A_std:  Optional[torch.Tensor] = None

    def _ensure_tensors(self, device: torch.device):
        """Lazy-initialize tensors on the correct device."""
        if self._T_mean is None or self._T_mean.device != device:
            self._T_mean = torch.from_numpy(self.scaler_T.mean_).to(device)
            self._T_std  = torch.from_numpy(self.scaler_T.std_).to(device)
            self._A_mean = torch.from_numpy(self.scaler_A.mean_).to(device)
            self._A_std  = torch.from_numpy(self.scaler_A.std_).to(device)

    def denormalize_tud(self, y_t_norm: torch.Tensor) -> torch.Tensor:
        """
        Convert normalized TUD vector back to physical space.

        Parameters
        ----------
        y_t_norm : torch.Tensor, shape (B, 3K)
            Normalized TUD vector.

        Returns
        -------
        y_t_phys : torch.Tensor, shape (B, 3K)
            Physical-space TUD vector.
        """
        self._ensure_tensors(y_t_norm.device)
        return y_t_norm * self._T_std + self._T_mean

    def denormalize_atm(self, y_a_norm: torch.Tensor) -> torch.Tensor:
        """
        Convert normalized atmospheric state back to physical space.

        Parameters
        ----------
        y_a_norm : torch.Tensor, shape (B, 3p)

        Returns
        -------
        y_a_phys : torch.Tensor, shape (B, 3p)
        """
        self._ensure_tensors(y_a_norm.device)
        return y_a_norm * self._A_std + self._A_mean

    def normalize_tud(self, y_t_phys: torch.Tensor) -> torch.Tensor:
        """Normalize physical TUD to model space."""
        self._ensure_tensors(y_t_phys.device)
        return (y_t_phys - self._T_mean) / self._T_std

    def normalize_atm(self, y_a_phys: torch.Tensor) -> torch.Tensor:
        """Normalize physical atmospheric state to model space."""
        self._ensure_tensors(y_a_phys.device)
        return (y_a_phys - self._A_mean) / self._A_std

    def state_dict(self) -> Dict:
        """Serialize for saving."""
        return {
            'scaler_T': self.scaler_T.state_dict(),
            'scaler_A': self.scaler_A.state_dict(),
        }

    @classmethod
    def from_state_dict(cls, state: Dict) -> 'PhysicsAwareNormalizer':
        """Reconstruct from saved state."""
        sc_T = StandardScaler()
        sc_T.load_state_dict(state['scaler_T'])
        sc_A = StandardScaler()
        sc_A.load_state_dict(state['scaler_A'])
        return cls(sc_T, sc_A)


# ===================================================================
# Tests
# ===================================================================

def _test_physics_normalizer():
    import numpy as np

    N, K, p = 100, 92, 40
    y_T = np.random.randn(N, 3*K).astype(np.float32) * 0.5 + 0.3
    y_A = np.random.randn(N, 3*p).astype(np.float32) * 10.0 + 250.0

    sc_T = StandardScaler().fit(y_T)
    sc_A = StandardScaler().fit(y_A)

    normalizer = PhysicsAwareNormalizer(sc_T, sc_A)

    y_T_t = torch.from_numpy(y_T[:5])
    y_T_norm = normalizer.normalize_tud(y_T_t)
    y_T_back = normalizer.denormalize_tud(y_T_norm)

    err = (y_T_t - y_T_back).abs().max().item()
    assert err < 1e-5, f"Round-trip error: {err}"
    print(f"[TEST] PhysicsAwareNormalizer round-trip error: {err:.2e} ✓")

    # Test serialization
    state = normalizer.state_dict()
    norm2 = PhysicsAwareNormalizer.from_state_dict(state)
    y_T_back2 = norm2.denormalize_tud(y_T_norm)
    err2 = (y_T_t - y_T_back2).abs().max().item()
    assert err2 < 1e-5
    print(f"[TEST] Serialization round-trip error: {err2:.2e} ✓")

    print("[TEST] PhysicsAwareNormalizer PASSED")


if __name__ == "__main__":
    _test_physics_normalizer()