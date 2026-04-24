"""
Radiative transfer physics for LWIR atmospheric compensation.

Implements Planck function, at-sensor radiance via the LWIR radiative
transfer equation, and brightness temperature inversion. All wavelengths
are in meters internally; spectral range covers 8.13–12.48 μm (SEBASS).

References
----------
Westing et al., "Multimodal Representation Learning and Set Attention
for LWIR In-Scene Atmospheric Compensation," IEEE JSTARS, vol. 14,
pp. 127-140, 2021.
"""

import torch
import numpy as np
from typing import Optional, Tuple, Union

# ---------------------------------------------------------------------------
# Physical constants (SI)
# ---------------------------------------------------------------------------
H_PLANCK = 6.62607015e-34   # Planck constant [J·s]
C_LIGHT  = 2.99792458e8     # Speed of light  [m/s]
K_BOLTZ  = 1.380649e-23     # Boltzmann const [J/K]

# First and second radiation constants (derived)
C1 = 2.0 * H_PLANCK * C_LIGHT ** 2   # 2hc²  [W·m²]
C2 = H_PLANCK * C_LIGHT / K_BOLTZ    # hc/k  [m·K]

# ---------------------------------------------------------------------------
# SEBASS instrument parameters
# ---------------------------------------------------------------------------
SEBASS_LAMBDA_MIN = 8.13e-6    # [m]
SEBASS_LAMBDA_MAX = 12.48e-6   # [m]
SEBASS_N_BANDS    = 92


def sebass_wavelengths(n_bands: int = SEBASS_N_BANDS,
                       lam_min: float = SEBASS_LAMBDA_MIN,
                       lam_max: float = SEBASS_LAMBDA_MAX,
                       device: Optional[torch.device] = None) -> torch.Tensor:
    """
    Return the SEBASS band-center wavelengths in meters.

    Parameters
    ----------
    n_bands : int
        Number of spectral bands (default 92).
    lam_min : float
        Shortest wavelength [m].
    lam_max : float
        Longest wavelength [m].
    device : torch.device, optional
        Target device.

    Returns
    -------
    wavelengths : torch.Tensor, shape (n_bands,)
        Band-center wavelengths in meters.
    """
    return torch.linspace(lam_min, lam_max, n_bands, device=device,
                          dtype=torch.float32)


# ===================================================================
# Planck function
# ===================================================================

def planck(wavelength: torch.Tensor,
           temperature: Union[float, torch.Tensor]) -> torch.Tensor:
    """
    Spectral radiance of a blackbody (Planck's law).

    B(λ, T) = (2hc² / λ⁵) / (exp(hc / λkT) − 1)

    Parameters
    ----------
    wavelength : torch.Tensor, shape (..., K)
        Wavelengths in **meters**.
    temperature : float or torch.Tensor, broadcastable
        Temperature(s) in Kelvin.

    Returns
    -------
    radiance : torch.Tensor, same shape as broadcast(wavelength, temperature)
        Spectral radiance [W / (m² · sr · m)].

    Notes
    -----
    Numerical guard: clamp the exponent to avoid overflow.
    """
    lam = wavelength
    T = temperature if isinstance(temperature, torch.Tensor) \
        else torch.tensor(temperature, dtype=lam.dtype, device=lam.device)

    exponent = C2 / (lam * T)
    exponent = torch.clamp(exponent, max=500.0)  # prevent overflow

    numerator   = C1 / (lam ** 5)
    denominator = torch.exp(exponent) - 1.0

    return numerator / denominator


# ===================================================================
# At-sensor radiance (LWIR radiative transfer equation)
# ===================================================================

def at_sensor_radiance(tau: torch.Tensor,
                       la: torch.Tensor,
                       ld: torch.Tensor,
                       emissivity: Union[float, torch.Tensor],
                       wavelength: torch.Tensor,
                       t_pixel: float = 300.0) -> torch.Tensor:
    """
    At-sensor radiance via the simplified LWIR equation.

    L(λ, ε) = τ(λ) · [ε · B(λ, T_pix) + (1 − ε) · Ld(λ)] + La(λ)

    Parameters
    ----------
    tau : torch.Tensor, shape (..., K)
        Atmospheric transmittance per band.
    la : torch.Tensor, shape (..., K)
        Upwelling (path) radiance per band.
    ld : torch.Tensor, shape (..., K)
        Downwelling radiance per band.
    emissivity : float or torch.Tensor, broadcastable
        Surface emissivity (scalar or per-band / per-sample).
    wavelength : torch.Tensor, shape (K,)
        Band-center wavelengths in meters.
    t_pixel : float
        Ground pixel temperature [K], default 300 K.

    Returns
    -------
    L_sensor : torch.Tensor, shape (..., K)
        At-sensor radiance per band.
    """
    eps = emissivity if isinstance(emissivity, torch.Tensor) \
        else torch.tensor(emissivity, dtype=tau.dtype, device=tau.device)

    B_pix = planck(wavelength, t_pixel)  # (K,)
    L_ground = eps * B_pix + (1.0 - eps) * ld
    L_sensor = tau * L_ground + la
    return L_sensor


# ===================================================================
# Brightness temperature (inverse Planck)
# ===================================================================

def brightness_temperature(wavelength: torch.Tensor,
                           radiance: torch.Tensor) -> torch.Tensor:
    """
    Invert the Planck function to obtain brightness temperature.

    T_BB(λ, L) = (hc / λk) / ln(2hc² / (λ⁵ · L) + 1)

    Parameters
    ----------
    wavelength : torch.Tensor, shape (..., K)
        Wavelengths in meters.
    radiance : torch.Tensor, shape (..., K)
        Spectral radiance [W / (m² · sr · m)].

    Returns
    -------
    T_bb : torch.Tensor
        Brightness temperature [K].
    """
    lam = wavelength
    # Guard against non-physical (≤0) radiance
    L_safe = torch.clamp(radiance, min=1e-30)

    arg = C1 / (lam ** 5 * L_safe) + 1.0
    T_bb = C2 / (lam * torch.log(arg))
    return T_bb


# ===================================================================
# Helper: split TUD vector into τ, La, Ld
# ===================================================================

def split_tud(y_t: torch.Tensor,
              K: int = SEBASS_N_BANDS) -> Tuple[torch.Tensor,
                                                  torch.Tensor,
                                                  torch.Tensor]:
    """
    Split a concatenated TUD vector [τ | La | Ld] into its three components.

    Parameters
    ----------
    y_t : torch.Tensor, shape (..., 3K)
        Concatenated TUD vector.
    K : int
        Number of spectral bands.

    Returns
    -------
    tau, la, ld : each torch.Tensor, shape (..., K)
    """
    tau = y_t[..., :K]
    la  = y_t[..., K:2*K]
    ld  = y_t[..., 2*K:3*K]
    return tau, la, ld


# ===================================================================
# Unit tests
# ===================================================================

def _test_planck():
    """Sanity-check Planck function against known peak (Wien's law)."""
    lam = sebass_wavelengths()
    B = planck(lam, 300.0)
    assert B.shape == (92,), f"Expected shape (92,), got {B.shape}"
    assert torch.all(B > 0), "Planck radiance must be positive"
    # Wien peak for 300 K ≈ 9.66 μm — within SEBASS range
    peak_idx = torch.argmax(B)
    peak_lam_um = lam[peak_idx].item() * 1e6
    print(f"[TEST] Planck peak at {peak_lam_um:.2f} μm for T=300K "
          f"(Wien's law ≈ 9.66 μm)")
    assert 8.0 < peak_lam_um < 12.5, "Peak outside SEBASS range!"
    print("[TEST] planck() PASSED")


def _test_brightness_temperature_roundtrip():
    """Verify that T_BB(planck(λ, T)) ≈ T."""
    lam = sebass_wavelengths()
    T_true = 300.0
    B = planck(lam, T_true)
    T_inv = brightness_temperature(lam, B)
    err = (T_inv - T_true).abs().max().item()
    print(f"[TEST] Round-trip BT error: {err:.2e} K")
    assert err < 1e-3, f"Round-trip error too large: {err}"
    print("[TEST] brightness_temperature() round-trip PASSED")


def _test_at_sensor_radiance():
    """Check at-sensor radiance for unit transmittance, zero path radiance."""
    lam = sebass_wavelengths()
    K = lam.shape[0]
    tau = torch.ones(K)
    la  = torch.zeros(K)
    ld  = torch.zeros(K)
    eps = 1.0
    L = at_sensor_radiance(tau, la, ld, eps, lam, t_pixel=300.0)
    B = planck(lam, 300.0)
    err = (L - B).abs().max().item()
    print(f"[TEST] tau=1, la=0, ld=0, eps=1 → L - B(300) max err = {err:.2e}")
    assert err < 1e-6
    print("[TEST] at_sensor_radiance() PASSED")


if __name__ == "__main__":
    _test_planck()
    _test_brightness_temperature_roundtrip()
    _test_at_sensor_radiance()
    print("\nAll radiative transfer tests passed ✓")