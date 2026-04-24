"""
losses/loss_functions_v2.py — Enhanced loss with normalization awareness.

Drop-in replacement for loss_functions.py when using normalized data.
"""

import torch
import torch.nn as nn
from typing import Optional, Dict

from losses.radiative_transfer import (
    planck, at_sensor_radiance, split_tud,
    sebass_wavelengths, SEBASS_N_BANDS
)


class TUDLossPhysicsAware(nn.Module):
    """
    TUD loss that operates in physical space even when model I/O
    is normalized.

    If denorm_mean and denorm_std are provided, the loss first
    denormalizes ŷ_T and y_T before computing the radiance term.
    The MSE term is computed in normalized space (consistent with
    gradient scaling).

    Parameters
    ----------
    K : int
        Number of spectral bands.
    M : int
        Number of grey-body emissivities.
    gamma : float
        Radiance regularization weight.
    t_pixel : float
        Pixel temperature [K].
    denorm_mean : torch.Tensor, optional, shape (3K,)
        Mean for denormalization. If None, assumes physical space input.
    denorm_std : torch.Tensor, optional, shape (3K,)
        Std for denormalization.
    """

    def __init__(self, K: int = SEBASS_N_BANDS, M: int = 10,
                 gamma: float = 0.5, t_pixel: float = 300.0,
                 denorm_mean: Optional[torch.Tensor] = None,
                 denorm_std: Optional[torch.Tensor] = None):
        super().__init__()
        self.K = K
        self.M = M
        self.gamma = gamma
        self.t_pixel = t_pixel

        self.register_buffer('wavelengths', sebass_wavelengths(K))
        self.register_buffer(
            'emissivities', torch.linspace(1.0 / M, 1.0, M))

        if denorm_mean is not None:
            self.register_buffer('denorm_mean', denorm_mean)
            self.register_buffer('denorm_std', denorm_std)
            self.use_denorm = True
        else:
            self.use_denorm = False

    def _denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """Convert from normalized to physical space."""
        if self.use_denorm:
            return x * self.denorm_std + self.denorm_mean
        return x

    def forward(self, y_t_hat: torch.Tensor,
                y_t: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        y_t_hat : torch.Tensor, shape (B, 3K)
        y_t : torch.Tensor, shape (B, 3K)

        Returns
        -------
        loss : torch.Tensor, scalar
        """
        B = y_t.shape[0]
        three_K = 3 * self.K

        # Term 1: MSE in (possibly normalized) TUD space
        mse_tud = torch.sum((y_t_hat - y_t) ** 2, dim=-1) / three_K

        # Term 2: MSE in physical at-sensor radiance space
        # Denormalize for physics computation
        y_t_hat_phys = self._denormalize(y_t_hat)
        y_t_phys = self._denormalize(y_t)

        tau_hat, la_hat, ld_hat = split_tud(y_t_hat_phys, self.K)
        tau_gt, la_gt, ld_gt = split_tud(y_t_phys, self.K)

        # Clamp transmittance to physical range for stability
        tau_hat = torch.clamp(tau_hat, min=0.001, max=1.0)
        tau_gt = torch.clamp(tau_gt, min=0.001, max=1.0)

        radiance_err = torch.zeros(B, device=y_t.device)

        for j in range(self.M):
            eps_j = self.emissivities[j]
            L_hat = at_sensor_radiance(tau_hat, la_hat, ld_hat,
                                        eps_j, self.wavelengths, self.t_pixel)
            L_gt = at_sensor_radiance(tau_gt, la_gt, ld_gt,
                                       eps_j, self.wavelengths, self.t_pixel)
            radiance_err += torch.sum((L_hat - L_gt) ** 2, dim=-1)

        radiance_err = radiance_err / (self.M * self.K)

        loss = mse_tud + self.gamma * radiance_err
        return loss.mean()